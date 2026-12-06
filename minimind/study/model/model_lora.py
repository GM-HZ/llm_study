# STUDY: 教学注释版；仅增加标记注释，不修改上游执行语句。
# STUDY: 上游 jingyaogong/minimind @ 96de8920ad12d888fb5c1c8ab4a42065f4c2ed98，Apache-2.0；见 ../LICENSE。
# STUDY: LoRA 参数高效训练：train_lora 调用 apply_lora 注入低秩分支，冻结 base，仅训练 adapter；save/load/merge 支持权重交付。输入最后轴 d_in，输出 d_out，rank=r。原始权重/LoRA 权重需一致配置；仅加载可信 checkpoint。
import torch
from torch import optim, nn


# 定义Lora网络结构
# STUDY: A [r,d_in]、B [d_out,r]；参数量 r(d_in+d_out)；增量 ΔW=(alpha/r)BA。
class LoRA(nn.Module):
    def __init__(self, in_features, out_features, rank, lora_alpha=None):
        super().__init__()
        self.rank = rank  # LoRA的秩（rank），控制低秩矩阵的大小
        # STUDY: alpha/r 控制增量幅度；rank 必须正，默认 alpha=rank。
        scaling = (rank if lora_alpha is None else lora_alpha) / rank
        # STUDY: 缩放保存为 FP32 buffer，随模型迁移但不参与梯度。
        self.register_buffer("scaling", torch.tensor(scaling, dtype=torch.float32))
        # STUDY: 输入 [...,d_in]→[...,r]；随机 A 打破对称。
        self.A = nn.Linear(in_features, rank, bias=False)  # 低秩矩阵A
        # STUDY: [...,r]→[...,d_out]；B 零初始化使初始增量为0。
        self.B = nn.Linear(rank, out_features, bias=False)  # 低秩矩阵B
        # 矩阵A高斯初始化
        self.A.weight.data.normal_(mean=0.0, std=0.02)
        # 矩阵B全0初始化
        self.B.weight.data.zero_()

    # STUDY: 返回 [...,d_out]，dtype/device 跟分支配置；梯度经过 B/A，不改变 base W。
    def forward(self, x):
        # STUDY: 两次线性变换避免显式构造大 ΔW，最后逐元素缩放。
        return self.B(self.A(x)) * self.scaling


# STUDY: 在符合条件的方阵 Linear 上附加 adapter 并包装 forward；非所有 Linear，重复调用可能重复包装。冻结参数由训练器处理。
def apply_lora(model, rank=16, lora_alpha=None):
    for name, module in model.named_modules():
        # STUDY: 此版本只选择 in_features==out_features 的线性层；GQA 的非方形 K/V 不一定被选中。
        if isinstance(module, nn.Linear) and module.in_features == module.out_features:
            lora = LoRA(module.in_features, module.out_features, rank=rank, lora_alpha=lora_alpha).to(model.device)
            setattr(module, "lora", lora)
            original_forward = module.forward

            # 显式绑定
            # STUDY: 默认参数捕获当前层函数，避免循环闭包引用最后一层；两路输出同形相加。
            def forward_with_lora(x, layer1=original_forward, layer2=lora):
                return layer1(x) + layer2(x)

            module.forward = forward_with_lora


# STUDY: 加载 adapter state，移除 DDP module. 前缀；strict=False 可能静默缺键，验证 rank 与名称。
def load_lora(model, path):
    state_dict = torch.load(path, map_location=model.device)
    state_dict = {(k[7:] if k.startswith('module.') else k): v for k, v in state_dict.items()}

    for name, module in model.named_modules():
        if hasattr(module, 'lora'):
            lora_state = {k.replace(f'{name}.lora.', ''): v for k, v in state_dict.items() if f'{name}.lora.' in k}
            module.lora.load_state_dict(lora_state, strict=False)


# STUDY: 只保存 adapter 参数/buffer；weight 半精度，scaling FP32；不等价完整模型。
def save_lora(model, path):
    raw_model = getattr(model, '_orig_mod', model)
    state_dict = {}
    for name, module in raw_model.named_modules():
        if hasattr(module, 'lora'):
            clean_name = name[7:] if name.startswith("module.") else name
            # STUDY: 按模块名构建稳定键，CPU 存储；half 可能损失精度。
            lora_state = {f'{clean_name}.lora.{k}': v.cpu().half() if k.endswith('.weight') else v.cpu().float()
                          for k, v in module.lora.state_dict().items()}
            state_dict.update(lora_state)
    torch.save(state_dict, path)


# STUDY: 推理交付：将 ΔW 加到原 weight 后保存无 adapter state；合并前后数值应在容差内一致。
def merge_lora(model, lora_path, save_path):
    load_lora(model, lora_path)
    raw_model = getattr(model, '_orig_mod', model)
    state_dict = {k: v.cpu().half() for k, v in raw_model.state_dict().items() if '.lora.' not in k}
    for name, module in raw_model.named_modules():
        # STUDY: 此版本只选择 in_features==out_features 的线性层；GQA 的非方形 K/V 不一定被选中。
        if isinstance(module, nn.Linear) and '.lora.' not in name:
            state_dict[f'{name}.weight'] = module.weight.data.clone().cpu().float()
            if hasattr(module, 'lora'):
                # STUDY: [d_out,r]@[r,d_in]→[d_out,d_in]；FP32 累积再转半精度保存，rank 是收缩轴。
                delta = (module.lora.B.weight.data.float() @ module.lora.A.weight.data.float()) * module.lora.scaling.float()
                # STUDY: 同形矩阵相加，输出合并权重；不修改当前原模块对象。
                state_dict[f'{name}.weight'] += delta.cpu()
            state_dict[f'{name}.weight'] = state_dict[f'{name}.weight'].half()
    torch.save(state_dict, save_path)
