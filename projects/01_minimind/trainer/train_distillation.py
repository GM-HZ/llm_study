# STUDY: 教学注释版；仅增加标记注释，不修改上游执行语句。
# STUDY: jingyaogong/minimind @ 96de8920ad12d888fb5c1c8ab4a42065f4c2ed98，Apache-2.0；见 ../LICENSE。
# STUDY: 蒸馏：冻结 teacher，student forward，shift+mask 对齐同一 tokenizer 词表，硬标签 CE 与温度 KL 混合。B/T/V=批/序列/词表，teacher/student hidden 可不同，token ID 语义必须相同。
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
from dataset.lm_dataset import SFTDataset
from trainer.trainer_utils import get_lr, Logger, is_main_process, lm_checkpoint, init_distributed_mode, setup_seed, init_model, SkipBatchSampler, resolve_dtype

warnings.filterwarnings('ignore')


# STUDY: 输入 student/teacher logits 最后一轴为同一词表；temperature>0；返回 KL（reduction 参数控制归约），温度平方用于梯度尺度补偿。
def distillation_loss(student_logits, teacher_logits, temperature=1.0, reduction='batchmean'):
    if student_logits.size(0) == 0 and reduction == 'batchmean':
        return student_logits.sum() * 0.0
    with torch.no_grad():
        # STUDY: 沿 V 得软目标概率，detach 阻断 teacher 梯度；温度越高分布通常越平滑。
        teacher_probs = F.softmax(teacher_logits / temperature, dim=-1).detach()

    # STUDY: 沿 V 得 log 概率，保留 student 梯度；KL 方向为 teacher||student。
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)

    # STUDY: KL(q_teacher || p_student)：输入 student logp 与 teacher prob [N,V]；batchmean 除 N，不除词表 V。
    kl = F.kl_div(
        student_log_probs,
        teacher_probs,
        reduction=reduction
    )
    # STUDY: 乘温度平方补偿软分布梯度尺度变化；返回标量（或由 reduction 决定的 tensor）。
    return (temperature ** 2) * kl


# STUDY: SFT batch [B,T]；冻结 teacher；对有效 token 做 CE/KL 加权，更新 student 并保存。
def train_epoch(epoch, loader, iters, teacher_model, lm_config_student, start_step=0, wandb=None, alpha=0.0, temperature=1.0):
    start_time = time.time()
    
    if teacher_model is not None:
        teacher_model.eval()
        # STUDY: teacher 固定，训练不更新其参数；teacher forward 仍占显存。
        teacher_model.requires_grad_(False)

    for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
        # STUDY: DataLoader CPU int64 [B,T]→训练 device；传输可能同步，pin_memory/non_blocking 需成对分析。
        input_ids = input_ids.to(args.device)
        # STUDY: 同形 [B,T] 目标 ID 或 -100；标签不需要梯度，模型内部 next-token shift。
        labels = labels.to(args.device)
        loss_mask = (labels[..., 1:] != -100).float()
        # STUDY: 按全局 microstep 计算学习率；与 optimizer 实际更新步数不同，累积变化会影响调度。
        lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate, args.warmup_ratio)
        # STUDY: 修改每个参数组当前 lr，AdamW 更新时读取；不是重新初始化 optimizer。
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # 前向传播（学生模型）
        # STUDY: 混合精度上下文只影响符合 autocast 规则的算子；CPU 通常 nullcontext，不能把所有参数视为半精度。
        with autocast_ctx:
            res = model(input_ids)
            # STUDY: [B,T,V]→[B,T-1,V]，与下一 token labels 对齐。
            student_logits = res.logits[..., :-1, :].contiguous()

        # 教师模型前向传播（只在eval & no_grad）
        if teacher_model is not None:
            with torch.no_grad():
                # STUDY: 同样 shift，教师与学生的 token 位置必须一致。
                teacher_logits = teacher_model(input_ids).logits[..., :-1, :].contiguous()
                vocab_size_student = student_logits.size(-1)
                # STUDY: 仅截断词表最后轴，要求两者相同 ID 映射；不同 tokenizer 不能靠截断对齐。
                teacher_logits = teacher_logits[..., :vocab_size_student]

        # ========== 计算损失 ==========
        # 1) Ground-Truth CE Loss
        shift_labels = labels[..., 1:].contiguous()
        # STUDY: [B,T-1]→[B(T-1)]，与展平 logits/labels 顺序一致。
        loss_mask_flat = loss_mask.view(-1)
        ce_loss = F.cross_entropy(
            student_logits.view(-1, student_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction='none'
        )
        # STUDY: 按有效 token 求平均 CE，epsilon 避免空 mask 除零；空监督仍应在数据侧检查。
        ce_loss_raw = torch.sum(ce_loss * loss_mask_flat) / (loss_mask_flat.sum() + 1e-8)
        if lm_config_student.use_moe: ce_loss = ce_loss_raw + res.aux_loss
        else: ce_loss = ce_loss_raw

        # 2) Distillation Loss
        if teacher_model is not None:
            # STUDY: 只在相应有效位置对比教师与学生分布；确认 V 轴、有效 token 归约与温度。
            distill_loss = distillation_loss(
                student_logits.view(-1, student_logits.size(-1))[loss_mask_flat == 1],
                teacher_logits.view(-1, teacher_logits.size(-1))[loss_mask_flat == 1],
                temperature=temperature
            )
        else:
            distill_loss = torch.tensor(0.0, device=args.device)

        # 3) 总损失 = alpha * CE + (1-alpha) * Distill
        # STUDY: alpha 权衡硬标签 CE/软标签 KL，除累积步数；teacher 不参与更新。
        loss = (alpha * ce_loss + (1 - alpha) * distill_loss) / args.accumulation_steps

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
            current_ce_loss = ce_loss_raw.item()
            current_aux_loss = res.aux_loss.item() if lm_config_student.use_moe else 0.0
            current_lr = optimizer.param_groups[-1]['lr']
            eta_min = spend_time / max(step - start_step, 1) * (iters - step) // 60
            
            Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, ce: {current_ce_loss:.4f}, aux_loss: {current_aux_loss:.4f}, distill: {distill_loss.item():.4f}, learning_rate: {current_lr:.8f}, epoch_time: {eta_min:.3f}min')
            
            if wandb:
                wandb.log({
                    "loss": current_loss,
                    "ce_loss": current_ce_loss,
                    "aux_loss": current_aux_loss,
                    "distill_loss": distill_loss.item() if teacher_model is not None else 0.0,
                    "learning_rate": current_lr,
                    "epoch_time": eta_min
                })

        # STUDY: 主进程写 checkpoint，避免 DDP rank 同时写文件；不自动保证处在累积更新边界。
        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            # STUDY: 暂时关闭 dropout 等训练行为；保存 state_dict 不需要反向计算。
            model.eval()
            moe_suffix = '_moe' if lm_config_student.use_moe else ''
            ckp = f'{args.save_dir}/{args.save_weight}_{lm_config_student.hidden_size}{moe_suffix}.pth'
            # STUDY: 解除 DDP 外层包装，使权重键与单卡模型兼容。
            raw_model = model.module if isinstance(model, DistributedDataParallel) else model
            raw_model = getattr(raw_model, '_orig_mod', raw_model)
            state_dict = raw_model.state_dict()
            # STUDY: 导出推理/阶段权重（CPU FP16），不包含完整 optimizer/RNG，不能当 bitwise resume。
            torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)
            # STUDY: 保存/恢复训练状态；路径、hidden_size、MoE 配置须匹配，见 trainer_utils。
            lm_checkpoint(lm_config_student, weight=args.save_weight, model=model, optimizer=optimizer, scaler=scaler, epoch=epoch, step=step, wandb=wandb, save_dir='../checkpoints')
            # STUDY: 恢复训练模式，否则下一轮 dropout 等行为会不同。
            model.train()
            del state_dict

        del input_ids, labels, loss_mask, res, student_logits, ce_loss, distill_loss, loss


if __name__ == "__main__":
    # 模拟用moe模型蒸馏dense模型，也可以用更大teacher_hidden_size模型蒸馏更小student_hidden_size的
    parser = argparse.ArgumentParser(description="MiniMind Knowledge Distillation")
    parser.add_argument("--save_dir", type=str, default="../out", help="模型保存目录")
    parser.add_argument('--save_weight', default='full_dist', type=str, help="保存权重的前缀名")
    parser.add_argument("--epochs", type=int, default=6, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=5e-6, help="初始学习率")
    parser.add_argument("--warmup_ratio", type=float, default=0.0, help="线性warmup占总步数比例，0为关闭")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="训练设备")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="混合精度类型")
    parser.add_argument("--num_workers", type=int, default=0 if os.name == 'nt' else 8, help="数据加载线程数")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--log_interval", type=int, default=100, help="日志打印间隔")
    parser.add_argument("--save_interval", type=int, default=100, help="模型保存间隔")
    parser.add_argument("--max_seq_len", type=int, default=340, help="训练的最大截断长度（中文1token≈1.5~1.7字符）")
    parser.add_argument("--data_path", type=str, default="../dataset/sft_t2t_mini.jsonl", help="训练数据路径")
    parser.add_argument('--student_hidden_size', default=768, type=int, help="学生模型隐藏层维度")
    parser.add_argument('--student_num_layers', default=8, type=int, help="学生模型隐藏层数量")
    parser.add_argument('--teacher_hidden_size', default=768, type=int, help="教师模型隐藏层维度")
    parser.add_argument('--teacher_num_layers', default=8, type=int, help="教师模型隐藏层数量")
    parser.add_argument('--student_use_moe', default=0, type=int, choices=[0, 1], help="学生模型是否使用MoE（0=否，1=是）")
    parser.add_argument('--teacher_use_moe', default=1, type=int, choices=[0, 1], help="教师模型是否使用MoE（0=否，1=是）")
    parser.add_argument('--from_student_weight', default='full_sft', type=str, help="学生模型基于哪个权重")
    parser.add_argument('--from_teacher_weight', default='full_sft', type=str, help="教师模型基于哪个权重")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="是否自动检测&续训（0=否，1=是）")
    parser.add_argument('--alpha', default=0.5, type=float, help="CE损失权重，总损失=alpha*CE+(1-alpha)*KL")
    parser.add_argument('--temperature', default=1.5, type=float, help="蒸馏温度（推荐范围1.0-2.0）")
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-Distillation", help="wandb项目名")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="是否使用torch.compile加速（0=否，1=是）")
    args = parser.parse_args()

    # ========== 1. 初始化环境和随机种子 ==========
    # STUDY: 若由 torchrun 启动则初始化 NCCL；每 rank 绑定本地 GPU，否则单进程。
    local_rank = init_distributed_mode()
    if dist.is_initialized(): args.device = f"cuda:{local_rank}"
    setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))
    
    # ========== 2. 配置目录、模型参数、检查ckp ==========
    os.makedirs(args.save_dir, exist_ok=True)
    lm_config_student = MiniMindConfig(hidden_size=args.student_hidden_size, num_hidden_layers=args.student_num_layers, use_moe=bool(args.student_use_moe))
    lm_config_teacher = MiniMindConfig(hidden_size=args.teacher_hidden_size, num_hidden_layers=args.teacher_num_layers, use_moe=bool(args.teacher_use_moe))
    # STUDY: 可选读取 resume 文件；模型/optimizer/epoch/step 等状态，与 from_weight 初始加载不是同一概念。
    ckp_data = lm_checkpoint(lm_config_student, weight=args.save_weight, save_dir='../checkpoints') if args.from_resume==1 else None
    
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
        wandb_run_name = f"MiniMind-Distill-S{args.student_hidden_size}T{args.teacher_hidden_size}-Epoch-{args.epochs}-BS-{args.batch_size}-LR-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)
    
    # ========== 5. 定义学生和教师模型 ==========
    # STUDY: 创建模型与 tokenizer，from_weight=none 不加载权重；其他值解析 out 中指定文件。
    model, tokenizer = init_model(lm_config_student, args.from_student_weight, device=args.device)
    Logger(f'学生模型总参数量：{sum(p.numel() for p in model.parameters()) / 1e6:.3f} M')
    teacher_model, _ = init_model(lm_config_teacher, args.from_teacher_weight, device=args.device)
    teacher_model.eval()
    # STUDY: teacher 固定，训练不更新其参数；teacher forward 仍占显存。
    teacher_model.requires_grad_(False)
    Logger(f'教师模型总参数量：{sum(p.numel() for p in teacher_model.parameters()) / 1e6:.3f} M')
    # STUDY: Dataset 是样本级生产者，DataLoader 组 batch；检查数据 schema、截断及监督 token。
    train_ds = SFTDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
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
            train_epoch(epoch, loader, len(loader) + skip, teacher_model, lm_config_student, start_step, wandb, args.alpha, args.temperature)
        else:
            train_epoch(epoch, loader, len(loader), teacher_model, lm_config_student, 0, wandb, args.alpha, args.temperature)
    
    # ========== 9. 清理分布进程 ==========
    if dist.is_initialized():
        dist.barrier()
        # STUDY: 释放通信进程组，所有 rank 应正常结束；故障恢复需要额外工程。
        dist.destroy_process_group()