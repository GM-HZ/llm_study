# STUDY: 教学注释版；仅增加标记注释，不修改上游执行语句。
# STUDY: jingyaogong/minimind @ 96de8920ad12d888fb5c1c8ab4a42065f4c2ed98，Apache-2.0；见 ../LICENSE。
# STUDY: 离线偏好对齐：DPODataset 已移位；chosen/rejected 合并 batch→固定 reference 与可训练 policy 的逐 token logprob→序列 logratio→DPO loss→optimizer。B=偏好对数，T=移位后长度，V=词表。无需在线 rollout。
import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import datasets  # noqa: F401  # Windows pyarrow/torch DLL conflict workaround (issue #771)
import argparse
import time
import warnings
import torch
import torch.nn.functional as F
import torch.distributed as dist
from contextlib import nullcontext
from torch import optim
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from model.model_minimind import MiniMindConfig
from dataset.lm_dataset import DPODataset
from trainer.trainer_utils import get_lr, Logger, is_main_process, lm_checkpoint, init_distributed_mode, setup_seed, init_model, SkipBatchSampler, resolve_dtype

warnings.filterwarnings('ignore')


# STUDY: logits [2B,T,V] 与合法 label [2B,T]，返回选中目标 token 的 logprob [2B,T]；不要传 -100 给 gather。
def logits_to_log_probs(logits, labels):
    # logits shape: (batch_size, seq_len, vocab_size)
    # labels shape: (batch_size, seq_len)
    # log_probs shape: (batch_size, seq_len)
    # STUDY: 沿 V 计算稳定 log-prob，保持 [2B,T,V]；不是对 T 归一化。
    log_probs = F.log_softmax(logits, dim=2)
    # STUDY: labels.unsqueeze(2) [2B,T,1]，沿词表轴 gather 后 squeeze→[2B,T]；梯度流向 logits。
    log_probs_per_token = torch.gather(log_probs, dim=2, index=labels.unsqueeze(2)).squeeze(-1)
    return log_probs_per_token


# STUDY: ref/policy logprob、mask 同形 [2B,T]；前 B 行 chosen，后 B 行 rejected；beta 正值，返回偏好对均值标量。
def dpo_loss(ref_log_probs, policy_log_probs, mask, beta):
    # ref_log_probs 和 policy_log_probs 都是 shape: (batch_size, seq_len)
    # STUDY: 逐 token 乘0/1 mask，沿 T 求和得到 [2B]；序列 logprob 是求和不是 token 平均。
    ref_log_probs = (ref_log_probs * mask).sum(dim=1)
    # STUDY: policy 同样 mask/求和；不同长度会影响序列 logprob，注意对比语义。
    policy_log_probs = (policy_log_probs * mask).sum(dim=1)

    # 将 chosen 和 rejected 数据分开
    # STUDY: 合并 batch 必须偶数且 chosen/rejected 一一对应。
    batch_size = ref_log_probs.shape[0]
    # STUDY: 前半 [B] chosen reference；与后半 rejected 同索引配对。
    chosen_ref_log_probs = ref_log_probs[:batch_size // 2]
    # STUDY: 后半 [B] rejected reference。
    reject_ref_log_probs = ref_log_probs[batch_size // 2:]
    # STUDY: 前半 policy chosen [B]。
    chosen_policy_log_probs = policy_log_probs[:batch_size // 2]
    # STUDY: 后半 policy rejected [B]。
    reject_policy_log_probs = policy_log_probs[batch_size // 2:]

    # STUDY: logπ(chosen)−logπ(rejected) [B]，policy 偏好差。
    pi_logratios = chosen_policy_log_probs - reject_policy_log_probs
    # STUDY: 参考模型偏好差 [B]，用来限制相对基线变化。
    ref_logratios = chosen_ref_log_probs - reject_ref_log_probs
    logits = pi_logratios - ref_logratios
    # STUDY: -log σ(beta*(policy_diff−ref_diff))；稳定 logsigmoid；相同 policy/ref 初值为 ln2。
    loss = -F.logsigmoid(beta * logits)
    return loss.mean()


# STUDY: 读取已 shift 的 chosen/rejected x/y/mask，policy 与 reference 分别 forward；reference 不反传，policy 更新。
def train_epoch(epoch, loader, iters, ref_model, lm_config, start_step=0, wandb=None, beta=0.1):
    start_time = time.time()

    for step, batch in enumerate(loader, start=start_step + 1):
        x_chosen = batch['x_chosen'].to(args.device)
        x_rejected = batch['x_rejected'].to(args.device)
        y_chosen = batch['y_chosen'].to(args.device)
        y_rejected = batch['y_rejected'].to(args.device)
        mask_chosen = batch['mask_chosen'].to(args.device)
        mask_rejected = batch['mask_rejected'].to(args.device)
        # STUDY: chosen/rejected 沿 batch 轴合并 [B,T]+[B,T]→[2B,T]。
        x = torch.cat([x_chosen, x_rejected], dim=0)
        # STUDY: 目标 ID 同批顺序，不能再次 shift。
        y = torch.cat([y_chosen, y_rejected], dim=0)
        # STUDY: [B,T]×2→[2B,T]，保持 chosen/rejected 顺序；1 代表 assistant 监督 token。
        mask = torch.cat([mask_chosen, mask_rejected], dim=0)

        # STUDY: 按全局 microstep 计算学习率；与 optimizer 实际更新步数不同，累积变化会影响调度。
        lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate, args.warmup_ratio)
        # STUDY: 修改每个参数组当前 lr，AdamW 更新时读取；不是重新初始化 optimizer。
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # STUDY: 混合精度上下文只影响符合 autocast 规则的算子；CPU 通常 nullcontext，不能把所有参数视为半精度。
        with autocast_ctx:
            with torch.no_grad():
                ref_outputs = ref_model(x)
                ref_logits = ref_outputs.logits
            # STUDY: 冻结 reference 的目标 token logprob，不需要梯度。
            ref_log_probs = logits_to_log_probs(ref_logits, y)
            
            outputs = model(x)
            logits = outputs.logits
            # STUDY: 当前 policy 的 logprob 保留计算图。
            policy_log_probs = logits_to_log_probs(logits, y)
            
            # STUDY: 根据相对参考模型的偏好 margin 计算标量。
            dpo_loss_val = dpo_loss(ref_log_probs, policy_log_probs, mask, beta=beta)
            # STUDY: MoE aux_loss 可与 DPO objective 相加。
            loss = dpo_loss_val + outputs.aux_loss
            # STUDY: 除以累积步数 A；每 microbatch backward，完整窗口近似平均梯度；末尾不足窗口或有效 token 数不等时并非精确全局 token 平均。
            loss = loss / args.accumulation_steps

        # STUDY: FP16 GradScaler 先放大 loss，反传累积到参数.grad；BF16/CPU 通常关闭 scaler。
        scaler.scale(loss).backward()

        # STUDY: 累积边界/末步才更新；保存恢复也应关注是否位于完整更新边界。
        if step % args.accumulation_steps == 0 or step == iters:
            # STUDY: 先恢复真实梯度尺度，后续 clip 阈值才有物理意义。
            scaler.unscale_(optimizer)
            # STUDY: 对参数梯度整体 L2 norm 裁剪，限制更新幅度，不是裁剪每个 logits。
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            # STUDY: 若梯度有限，执行 optimizer 更新；FP16 溢出时可能跳过该步。
            scaler.step(optimizer)
            # STUDY: 更新动态 loss scale，依据溢出检测调整。
            scaler.update()
            # STUDY: 清理上一累积窗口的梯度；set_to_none=True 可减少写入，不等同把所有参数置0。
            optimizer.zero_grad(set_to_none=True)

        if step % args.log_interval == 0 or step == iters:
            spend_time = time.time() - start_time
            # STUDY: 从标量取 Python 数，可能 GPU 同步；乘累积因子只用于还原显示尺度。
            current_loss = loss.item() * args.accumulation_steps
            current_dpo_loss = dpo_loss_val.item()
            current_aux_loss = outputs.aux_loss.item()
            current_lr = optimizer.param_groups[-1]['lr']
            eta_min = spend_time / max(step - start_step, 1) * (iters - step) // 60
            
            Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, dpo_loss: {current_dpo_loss:.4f}, aux_loss: {current_aux_loss:.4f}, learning_rate: {current_lr:.8f}, epoch_time: {eta_min:.3f}min')
            
            if wandb: wandb.log({"loss": current_loss, "dpo_loss": current_dpo_loss, "aux_loss": current_aux_loss, "learning_rate": current_lr, "epoch_time": eta_min})

        # STUDY: 主进程写 checkpoint，避免 DDP rank 同时写文件；不自动保证处在累积更新边界。
        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            # STUDY: 暂时关闭 dropout 等训练行为；保存 state_dict 不需要反向计算。
            model.eval()
            moe_suffix = '_moe' if lm_config.use_moe else ''
            ckp = f'{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
            # STUDY: 解除 DDP 外层包装，使权重键与单卡模型兼容。
            raw_model = model.module if isinstance(model, DistributedDataParallel) else model
            raw_model = getattr(raw_model, '_orig_mod', raw_model)
            state_dict = raw_model.state_dict()
            # STUDY: 导出推理/阶段权重（CPU FP16），不包含完整 optimizer/RNG，不能当 bitwise resume。
            torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)
            # STUDY: 保存/恢复训练状态；路径、hidden_size、MoE 配置须匹配，见 trainer_utils。
            lm_checkpoint(lm_config, weight=args.save_weight, model=model, optimizer=optimizer, scaler=scaler, epoch=epoch, step=step, wandb=wandb, save_dir='../checkpoints')
            # STUDY: 恢复训练模式，否则下一轮 dropout 等行为会不同。
            model.train()
            del state_dict

        del x_chosen, x_rejected, y_chosen, y_rejected, mask_chosen, mask_rejected, x, y, mask
        del ref_outputs, ref_logits, ref_log_probs, outputs, logits, policy_log_probs, loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MiniMind DPO (Direct Preference Optimization)")
    parser.add_argument("--save_dir", type=str, default="../out", help="模型保存目录")
    parser.add_argument('--save_weight', default='dpo', type=str, help="保存权重的前缀名")
    parser.add_argument("--epochs", type=int, default=1, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=4, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=4e-8, help="初始学习率（建议<=5e-8避免遗忘）")
    parser.add_argument("--warmup_ratio", type=float, default=0.0, help="线性warmup占总步数比例，0为关闭")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="训练设备")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="混合精度类型")
    parser.add_argument("--num_workers", type=int, default=0 if os.name == 'nt' else 8, help="数据加载线程数")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--log_interval", type=int, default=100, help="日志打印间隔")
    parser.add_argument("--save_interval", type=int, default=100, help="模型保存间隔")
    parser.add_argument('--hidden_size', default=768, type=int, help="隐藏层维度")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="隐藏层数量")
    parser.add_argument('--max_seq_len', default=1024, type=int, help="训练的最大截断长度（中文1token≈1.5~1.7字符）")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="是否使用MoE架构（0=否，1=是）")
    parser.add_argument("--data_path", type=str, default="../dataset/dpo.jsonl", help="DPO训练数据路径")
    parser.add_argument('--from_weight', default='full_sft', type=str, help="基于哪个权重训练")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="是否自动检测&续训（0=否，1=是）")
    parser.add_argument('--beta', default=0.15, type=float, help="DPO中的beta参数")
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-DPO", help="wandb项目名")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="是否使用torch.compile加速（0=否，1=是）")
    args = parser.parse_args()

    # ========== 1. 初始化环境和随机种子 ==========
    # STUDY: 若由 torchrun 启动则初始化 NCCL；每 rank 绑定本地 GPU，否则单进程。
    local_rank = init_distributed_mode()
    if dist.is_initialized(): args.device = f"cuda:{local_rank}"
    setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))
    
    # ========== 2. 配置目录、模型参数、检查ckp ==========
    os.makedirs(args.save_dir, exist_ok=True)
    # STUDY: 将 CLI hidden_size/layers/use_moe 转结构配置；其他 head/词表默认值来自 MiniMindConfig。
    lm_config = MiniMindConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers, use_moe=bool(args.use_moe))
    # STUDY: 可选读取 resume 文件；模型/optimizer/epoch/step 等状态，与 from_weight 初始加载不是同一概念。
    ckp_data = lm_checkpoint(lm_config, weight=args.save_weight, save_dir='../checkpoints') if args.from_resume==1 else None
    
    # ========== 3. 设置混合精度 ==========
    device_type = "cuda" if torch.device(args.device).type == "cuda" else "cpu"
    # STUDY: 根据 GPU 原生 BF16 能力回退 FP16；设备与 torch 版本仍需验证。
    args.dtype = resolve_dtype(args.dtype, args.device)
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    # STUDY: CUDA 使用 autocast，CPU 不启用该 CUDA AMP 路径。
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)
    
    # ========== 4. 配wandb ==========
    wandb = None
    if args.use_wandb and is_main_process():
        import swanlab as wandb
        wandb_id = ckp_data.get('wandb_id') if ckp_data else None
        resume = 'must' if wandb_id else None
        wandb_run_name = f"MiniMind-DPO-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LR-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)
    
    # ========== 5. 定义模型和参考模型 ==========
    # STUDY: 创建模型与 tokenizer，from_weight=none 不加载权重；其他值解析 out 中指定文件。
    model, tokenizer = init_model(lm_config, args.from_weight, device=args.device)
    Logger(f'策略模型总参数量：{sum(p.numel() for p in model.parameters()) / 1e6:.3f} M')
    # 初始化参考模型（ref_model冻结）
    ref_model, _ = init_model(lm_config, args.from_weight, device=args.device)
    ref_model.eval()
    # STUDY: 冻结 reference；它提供比较基线，不参与 optimizer 更新。
    ref_model.requires_grad_(False)
    Logger(f'参考模型总参数量：{sum(p.numel() for p in ref_model.parameters()) / 1e6:.3f} M')
    
    # STUDY: Dataset 是样本级生产者，DataLoader 组 batch；检查数据 schema、截断及监督 token。
    train_ds = DPODataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    # STUDY: DDP 划分样本，各 rank batch 独立；每轮 set_epoch 控制 shuffle。
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    # STUDY: 只对 FP16 开启动态缩放；不是每次都执行真实 optimizer step。
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))
    # STUDY: 优化器保存一阶/二阶矩，与权重一起决定续训状态；只传可训练参数时才节省相应状态。
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)
    
    # ========== 6. 从ckp恢复状态 ==========
    start_epoch, start_step = 0, 0
    if ckp_data:
        # STUDY: 恢复训练权重；同一架构才可一致加载。
        model.load_state_dict(ckp_data['model'])
        # STUDY: 恢复动量与参数组 step，不等价只恢复权重。
        optimizer.load_state_dict(ckp_data['optimizer'])
        if ckp_data.get('scaler'): scaler.load_state_dict(ckp_data['scaler'])
        start_epoch = ckp_data['epoch']
        start_step = ckp_data.get('step', 0)
    
    # ========== 7. 编译和分布式包装 ==========
    # STUDY: 可选 torch.compile，首次编译有开销且可能影响可调试性；先关闭验证正确性。
    if args.use_compile == 1:
        model = torch.compile(model)
        Logger('torch.compile enabled')
    if dist.is_initialized():
        # STUDY: 每 rank 持有模型副本，梯度 all-reduce；不是张量/流水线切分。
        model = DistributedDataParallel(model, device_ids=[local_rank])
    
    # ========== 8. 开始训练 ==========
    # STUDY: 从恢复 epoch 开始，注意 start_step 对当前轮采样的影响。
    for epoch in range(start_epoch, args.epochs):
        train_sampler and train_sampler.set_epoch(epoch)
        setup_seed(42 + epoch); indices = torch.randperm(len(train_ds)).tolist()
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        # STUDY: 按 sampler 的索引组 batch 并跳过恢复前已消费批次；不能保证恢复全部随机状态。
        batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
        # STUDY: 组定长张量为 [B,T]；worker 数与数据加载、内存和随机性相关。
        loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers, pin_memory=True)
        if skip > 0: 
            Logger(f'Epoch [{epoch + 1}/{args.epochs}]: 跳过前{start_step}个step，从step {start_step + 1}开始')
            train_epoch(epoch, loader, len(loader) + skip, ref_model, lm_config, start_step, wandb, args.beta)
        else:
            train_epoch(epoch, loader, len(loader), ref_model, lm_config, 0, wandb, args.beta)
    
    # ========== 9. 清理分布进程 ==========
    if dist.is_initialized():
        dist.barrier()
        # STUDY: 释放通信进程组，所有 rank 应正常结束；故障恢复需要额外工程。
        dist.destroy_process_group()