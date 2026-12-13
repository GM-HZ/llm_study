# STUDY: 教学注释版；仅增加标记注释，不修改上游执行语句。
# STUDY: jingyaogong/minimind @ 96de8920ad12d888fb5c1c8ab4a42065f4c2ed98，Apache-2.0；见 ../LICENSE。
# STUDY: 原始权重训练：__main__ 配置/设备/seed→init_model→PretrainDataset→DataLoader→train_epoch→AdamW/checkpoint。B=每 rank microbatch，T=序列长度，V=词表，A=累积步数；forward/CE/aux 后更新。默认 from_weight=none；数据路径相对 trainer/。
import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import datasets  # noqa: F401  # Windows pyarrow/torch DLL conflict workaround (issue #771)
import argparse
import time
import warnings
import torch
import torch.distributed as dist
from contextlib import nullcontext
from torch import optim, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from model.model_minimind import MiniMindConfig
from dataset.lm_dataset import PretrainDataset
from trainer.trainer_utils import get_lr, Logger, is_main_process, lm_checkpoint, init_distributed_mode, setup_seed, init_model, SkipBatchSampler, resolve_dtype

warnings.filterwarnings('ignore')


# STUDY: 输入 epoch、loader、总 microsteps、可选 start_step；读全局 model/optimizer/args/scaler，修改权重/梯度/学习率并写日志/文件。最后一个 step 也触发更新。每个 batch 见下方 shape。
def train_epoch(epoch, loader, iters, start_step=0, wandb=None):
    start_time = time.time()
    for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
        # STUDY: DataLoader CPU int64 [B,T]→训练 device；传输可能同步，pin_memory/non_blocking 需成对分析。
        input_ids = input_ids.to(args.device)
        # STUDY: 同形 [B,T] 目标 ID 或 -100；标签不需要梯度，模型内部 next-token shift。
        labels = labels.to(args.device)
        # STUDY: 按全局 microstep 计算学习率；与 optimizer 实际更新步数不同，累积变化会影响调度。
        lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate, args.warmup_ratio)
        # STUDY: 修改每个参数组当前 lr，AdamW 更新时读取；不是重新初始化 optimizer。
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # STUDY: 混合精度上下文只影响符合 autocast 规则的算子；CPU 通常 nullcontext，不能把所有参数视为半精度。
        with autocast_ctx:
            # STUDY: 模型 forward：[B,T]→logits [B,T,V]，内部 shift 后 CE；aux_loss 为 MoE 标量。
            res = model(input_ids, labels=labels)
            # STUDY: CE 与专家负载辅助项相加为标量，dense aux 为0。
            loss = res.loss + res.aux_loss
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
            current_aux_loss = res.aux_loss.item() if res.aux_loss is not None else 0.0
            current_logits_loss = current_loss - current_aux_loss
            current_lr = optimizer.param_groups[-1]['lr']
            eta_min = spend_time / max(step - start_step, 1) * (iters - step) // 60
            Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, logits_loss: {current_logits_loss:.4f}, aux_loss: {current_aux_loss:.4f}, lr: {current_lr:.8f}, epoch_time: {eta_min:.1f}min')
            if wandb: wandb.log({"loss": current_loss, "logits_loss": current_logits_loss, "aux_loss": current_aux_loss, "learning_rate": current_lr, "epoch_time": eta_min})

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

        del input_ids, labels, res, loss


# STUDY: 真正训练入口；import 此模块不执行训练，但依赖和全局路径有副作用。
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MiniMind Pretraining")
    parser.add_argument("--save_dir", type=str, default="../out", help="模型保存目录")
    parser.add_argument('--save_weight', default='pretrain', type=str, help="保存权重的前缀名")
    parser.add_argument("--epochs", type=int, default=2, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=5e-4, help="初始学习率")
    parser.add_argument("--warmup_ratio", type=float, default=0.0, help="线性warmup占总步数比例，0为关闭")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="训练设备")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="混合精度类型")
    parser.add_argument("--num_workers", type=int, default=0 if os.name == 'nt' else 8, help="数据加载线程数")
    parser.add_argument("--accumulation_steps", type=int, default=8, help="梯度累积步数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--log_interval", type=int, default=100, help="日志打印间隔")
    parser.add_argument("--save_interval", type=int, default=1000, help="模型保存间隔")
    parser.add_argument('--hidden_size', default=768, type=int, help="隐藏层维度")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="隐藏层数量")
    parser.add_argument('--max_seq_len', default=340, type=int, help="训练的最大截断长度（中文1token≈1.5~1.7字符）")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="是否使用MoE架构（0=否，1=是）")
    parser.add_argument('--seed', default=42, type=int, help="随机种子（DDP下每个rank为seed+rank，每轮为seed+epoch）")
    parser.add_argument("--data_path", type=str, default="../dataset/pretrain_t2t_mini.jsonl", help="预训练数据路径")
    # STUDY: none 是随机初始化训练；否则从已有权重继续，不等于 from_resume 恢复 optimizer。
    parser.add_argument('--from_weight', default='none', type=str, help="基于哪个权重训练，为none则从头开始")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="是否自动检测&续训（0=否，1=是）")
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-Pretrain", help="wandb项目名")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="是否使用torch.compile加速（0=否，1=是）")
    args = parser.parse_args()

    # ========== 1. 初始化环境和随机种子 ==========
    # STUDY: 若由 torchrun 启动则初始化 NCCL；每 rank 绑定本地 GPU，否则单进程。
    local_rank = init_distributed_mode()
    if dist.is_initialized(): args.device = f"cuda:{local_rank}"
    # STUDY: 设置 Python/NumPy/Torch 种子；跨设备、版本和多 worker 不保证完全确定。
    setup_seed(args.seed + (dist.get_rank() if dist.is_initialized() else 0))
    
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
        wandb_run_name = f"MiniMind-Pretrain-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)
    
    # ========== 5. 定义模型、数据、优化器 ==========
    # STUDY: 创建模型与 tokenizer，from_weight=none 不加载权重；其他值解析 out 中指定文件。
    model, tokenizer = init_model(lm_config, args.from_weight, device=args.device)
    # STUDY: Dataset 是样本级生产者，DataLoader 组 batch；检查数据 schema、截断及监督 token。
    train_ds = PretrainDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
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
        # STUDY: 设置 Python/NumPy/Torch 种子；跨设备、版本和多 worker 不保证完全确定。
        setup_seed(args.seed + epoch); indices = torch.randperm(len(train_ds)).tolist()
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        # STUDY: 按 sampler 的索引组 batch 并跳过恢复前已消费批次；不能保证恢复全部随机状态。
        batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
        # STUDY: 组定长张量为 [B,T]；worker 数与数据加载、内存和随机性相关。
        loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers, pin_memory=True)
        if skip > 0: 
            Logger(f'Epoch [{epoch + 1}/{args.epochs}]: 跳过前{start_step}个step，从step {start_step + 1}开始')
            train_epoch(epoch, loader, len(loader) + skip, start_step, wandb)
        else:
            train_epoch(epoch, loader, len(loader), 0, wandb)
    
    # ========== 9. 清理分布进程 ==========
    if dist.is_initialized():
        dist.barrier()
        # STUDY: 释放通信进程组，所有 rank 应正常结束；故障恢复需要额外工程。
        dist.destroy_process_group()