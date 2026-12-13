# STUDY: 教学注释版；仅增加标记注释，不修改上游执行语句。
# STUDY: 上游 jingyaogong/minimind @ 96de8920ad12d888fb5c1c8ab4a42065f4c2ed98，Apache-2.0；见 ../LICENSE。
# STUDY: 模型核心：Config → Embedding → L 个 PreNorm Decoder Block → final RMSNorm → LM head → CE 或生成。上游 train_pretrain/SFT/RL/eval_llm 均复用本文件。训练不缓存 KV；生成使用逐层 cache。B=批大小，T=本轮 token 数，S=历史长度，Tk=S+T，D=hidden，Hq/Hkv=Q/KV head 数，Dh=head_dim，I=FFN 宽度，V=词表，E=专家数，K=top-k。dtype/device 由模型与输入决定；下面标记具体 FP32、布局和梯度边界。详见 llm_study/study/minimind/docs/tensor-shapes.md。
import math, torch, torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import MoeCausalLMOutputWithPast

# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
#                                     MiniMind Config
# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
# STUDY: 配置契约：D/Hq 决定默认 Dh，Hq 应为 Hkv 整数倍、Dh 偶数；use_moe 选择 dense/专家路径，所有 checkpoint 的结构配置必须匹配。
class MiniMindConfig(PretrainedConfig):
    model_type = "minimind"
    # STUDY: 构造配置对象并传递基础 PretrainedConfig；kwargs 决定词表、头数、dropout 和位置参数，配置应保存以重建 checkpoint。
    def __init__(self, hidden_size=768, num_hidden_layers=8, use_moe=False, **kwargs):
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.use_moe = use_moe
        self.dropout = kwargs.get("dropout", 0.0)
        self.vocab_size = kwargs.get("vocab_size", 6400)
        self.bos_token_id = kwargs.get("bos_token_id", 1)
        self.eos_token_id = kwargs.get("eos_token_id", 2)
        self.flash_attn = kwargs.get("flash_attn", True)
        self.num_attention_heads = kwargs.get("num_attention_heads", 8)
        self.num_key_value_heads = kwargs.get("num_key_value_heads", 4)
        # STUDY: D 默认拆为 Hq×Dh；若显式指定 Dh，则 Q 投影宽度由 Hq×Dh 决定。
        self.head_dim = kwargs.get("head_dim", self.hidden_size // self.num_attention_heads)
        self.hidden_act = kwargs.get("hidden_act", 'silu')
        # STUDY: FFN 中间宽度按 ceil(D*pi/64)*64 对齐；不是 attention 的 head 维度。
        self.intermediate_size = kwargs.get("intermediate_size", math.ceil(hidden_size * math.pi / 64) * 64)
        self.max_position_embeddings = kwargs.get("max_position_embeddings", 32768)
        self.rms_norm_eps = kwargs.get("rms_norm_eps", 1e-6)
        self.rope_theta = kwargs.get("rope_theta", 1e6)
        self.tie_word_embeddings = kwargs.get("tie_word_embeddings", True)
        self.inference_rope_scaling = kwargs.get("inference_rope_scaling", False)
        # STUDY: 可选 YaRN 扩展频率；位置容量不意味着训练时覆盖相同长度。
        self.rope_scaling = {
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 16,
            "original_max_position_embeddings": 2048,
            "attention_factor": 1.0,
            "type": "yarn"
        } if self.inference_rope_scaling else None
        ### MoE specific configs (ignored if use_moe = False)
        self.num_experts = kwargs.get("num_experts", 4)
        self.num_experts_per_tok = kwargs.get("num_experts_per_tok", 1)
        self.moe_intermediate_size = kwargs.get("moe_intermediate_size", self.intermediate_size)
        self.norm_topk_prob = kwargs.get("norm_topk_prob", True)
        self.router_aux_loss_coef = kwargs.get("router_aux_loss_coef", 5e-4)

# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
#                                     MiniMind Model
# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
# STUDY: RMSNorm 在最后一个特征轴归一化，不减均值；weight [dim] 是可训练缩放。
class RMSNorm(torch.nn.Module):
    # STUDY: dim 是最后轴宽度，weight [dim] 初始化为1，eps 用于数值稳定。
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    # STUDY: x [...,dim] → 同形；沿最后轴求 mean(x²) 得 [...,1]，广播 rsqrt(mean+eps)，eps 防止除零。
    def norm(self, x):
        # STUDY: 逐元素缩放，梯度同时经分子与 RMS 分母传播；非 BatchNorm。
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    # STUDY: 输入 x [...,dim]，返回同 shape/dtype/device；FP32 中间归一化，梯度流到 x 与 weight。
    def forward(self, x):
        # STUDY: 先 x.float() 降低平方/均值的低精度风险；[dim] 权重广播到前置轴，返回原 dtype。
        return (self.weight * self.norm(x.float())).type_as(x)

# STUDY: 生成 cos/sin 位置表 [end,Dh]，不是可训练 embedding；需要偶数 Dh；可选 YaRN 调整频率。
def precompute_freqs_cis(dim: int, end: int = int(32 * 1024), rope_base: float = 1e6, rope_scaling: dict = None):
    # STUDY: 偶数特征索引 [Dh/2] → 逆频率 1/base^(2i/Dh)，每对特征共享频率。
    freqs, attn_factor = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)), 1.0
    if rope_scaling is not None: # YaRN: f'(i) = f(i)((1-γ) + γ/s), where γ∈[0,1] is linear ramp
        orig_max, factor, beta_fast, beta_slow, attn_factor = (
            rope_scaling.get("original_max_position_embeddings", 2048), rope_scaling.get("factor", 16),
            rope_scaling.get("beta_fast", 32.0), rope_scaling.get("beta_slow", 1.0), rope_scaling.get("attention_factor", 1.0)
        )
        if end / orig_max > 1.0:
            inv_dim = lambda b: (dim * math.log(orig_max / (b * 2 * math.pi))) / (2 * math.log(rope_base))
            low, high = max(math.floor(inv_dim(beta_fast)), 0), min(math.ceil(inv_dim(beta_slow)), dim // 2 - 1)
            # STUDY: 按频率维构造线性 ramp [Dh/2]，限制在 [0,1]；插值决定缩放程度。
            ramp = torch.clamp((torch.arange(dim // 2, device=freqs.device).float() - low) / max(high - low, 0.001), 0, 1)
            # STUDY: 逐元素调整逆频率；高低频率混合影响长位置旋转角。
            freqs = freqs * (1 - ramp + ramp / factor)
    # STUDY: 位置 [end]；外积前每个位置与每个频率独立。
    t = torch.arange(end, device=freqs.device)
    # STUDY: [end] outer [Dh/2] → [end,Dh/2]，角度 p×freq；FP32 表。
    freqs = torch.outer(t, freqs).float()
    # STUDY: 沿特征轴复制为 [end,Dh]，匹配 rotate_half 前后半配对布局。
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * attn_factor
    # STUDY: sin 同形；乘 attention_factor 是 YaRN 路径可选缩放。
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * attn_factor
    return freqs_cos, freqs_sin

# STUDY: Q [B,T,Hq,Dh]、K [B,T,Hkv,Dh]，cos/sin [T,Dh]；输出同形，V 不做旋转。
def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    # STUDY: 最后轴前后半分块；[-后半,前半] 实现二维旋转的正交配对。
    def rotate_half(x): return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)
    # STUDY: cos.unsqueeze(1) [T,1,Dh] → 广播 B/Hq；q*cos+rotate(q)*sin，最后恢复 q.dtype。
    q_embed = ((q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))).to(q.dtype)
    # STUDY: 相同位置角广播 Hkv，保持 KV heads 较少的布局。
    k_embed = ((k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))).to(k.dtype)
    return q_embed, k_embed

# STUDY: 输入 [B,Tk,Hkv,Dh]，n_rep=Hq/Hkv；返回 [B,Tk,Hq,Dh]，每个 KV head 连续供一组 Q heads 使用。
def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_rep == 1: return x
    # STUDY: 插入重复轴 [B,Tk,Hkv,1,Dh]，expand 到 n_rep，再合并相邻 head/rep；expand 可是 stride=0 视图，reshape 可能物化复制。
    return (x[:, :, :, None, :].expand(bs, slen, num_key_value_heads, n_rep, head_dim).reshape(bs, slen, num_key_value_heads * n_rep, head_dim))

# STUDY: GQA 因果自注意力：线性投影→拆头→Q/K norm+RoPE→可选 KV 拼接→repeat→SDPA/显式 attention→合头→输出投影。
class Attention(nn.Module):
    # STUDY: 根据 MiniMindConfig 分配 Q/K/V/O 四个无 bias Linear 和 Q/K RMSNorm；Hq/Hkv/Dh 决定投影及缓存形状。
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.num_key_value_heads = config.num_attention_heads if config.num_key_value_heads is None else config.num_key_value_heads
        self.n_local_heads = config.num_attention_heads
        self.n_local_kv_heads = self.num_key_value_heads
        # STUDY: 分组倍率 Hq/Hkv；若配置不能整除，后续 Q/K head 轴不匹配。
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        # STUDY: D 默认拆为 Hq×Dh；若显式指定 Dh，则 Q 投影宽度由 Hq×Dh 决定。
        self.head_dim = config.head_dim
        self.is_causal = True
        # STUDY: Linear 权重 [Hq*Dh,D]，输入 [B,T,D] → Q [B,T,Hq*Dh]。
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=False)
        # STUDY: K [B,T,Hkv*Dh]，较少 KV head 降低参数量/缓存。
        self.k_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        # STUDY: V 同 K 宽度，但不参与 QK 点积/位置旋转。
        self.v_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        # STUDY: 合并 Hq×Dh 后投影回 D，确保与残差同形。
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)
        # STUDY: 在每个 Q head 的 Dh 轴归一化，而非跨所有 Hq。
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        # STUDY: 在每个 KV head 的 Dh 轴归一化。
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout = config.dropout
        # STUDY: 是否可调用 SDPA；实际 kernel（flash/memory efficient/math）由 PyTorch 后端选择。
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention') and config.flash_attn

    # STUDY: 输入 x [B,T,D]；位置表切片 [T,Dh]；past=(K,V) [B,S,Hkv,Dh] 或 None；mask [B,Tk] 中 1 可见。返回 [B,T,D] 及可选 cache。显式注意力算量 O(B Hq T Tk Dh)。
    def forward(self, x, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        bsz, seq_len, _ = x.shape
        # STUDY: 三个独立线性投影，共享输入但权重不同；Q、K、V 是特征而非 token ID。
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        # STUDY: [B,T,Hq*Dh] → [B,T,Hq,Dh]，拆最后轴，不交换 token/head。
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
        # STUDY: [B,T,Hkv*Dh] → [B,T,Hkv,Dh]，保持 KV heads 少于 Q。
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        # STUDY: V 拆头同 K，元素数不变。
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        # STUDY: Q/K 按 Dh 归一化后再旋转位置；V 保持不变。
        xq, xk = self.q_norm(xq), self.k_norm(xk)
        cos, sin = position_embeddings
        # STUDY: Q/K 旋转前后 shape 不变；位置角只对应本轮 T 个位置。
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)
        if past_key_value is not None:
            # STUDY: 沿 T 轴拼接历史 [B,S,Hkv,Dh] 与本轮 [B,T,Hkv,Dh] → [B,Tk,Hkv,Dh]；cat 通常分配新缓存。
            xk = torch.cat([past_key_value[0], xk], dim=1)
            # STUDY: V 同样沿序列轴增长；K/V 历史长度必须一致。
            xv = torch.cat([past_key_value[1], xv], dim=1)
        # STUDY: 保存未 repeat 的 KV layout，避免按 Hq 持久存储；use_cache=False 返回 None。
        past_kv = (xk, xv) if use_cache else None
        # STUDY: Q [B,T,Hq,Dh]→[B,Hq,T,Dh]；K/V repeat 后 [B,Tk,Hq,Dh]→[B,Hq,Tk,Dh]，head 作为 batch 轴。transpose 常为视图。
        xq, xk, xv = (xq.transpose(1, 2), repeat_kv(xk, self.n_rep).transpose(1, 2), repeat_kv(xv, self.n_rep).transpose(1, 2))
        # STUDY: 条件选择 SDPA：有历史的因果路径不直接假设等长 causal mask；padding mask 非全1时使用显式实现。torch.all 可能设备同步。
        if self.flash and (seq_len > 1) and (not self.is_causal or past_key_value is None) and (attention_mask is None or torch.all(attention_mask == 1)):
            # STUDY: SDPA 输入 [B,Hq,T,Dh],[B,Hq,Tk,Dh]，输出 [B,Hq,T,Dh]；训练 dropout，eval dropout=0。
            output = F.scaled_dot_product_attention(xq, xk, xv, dropout_p=self.dropout if self.training else 0.0, is_causal=self.is_causal)
        else:
            # STUDY: K 转 [B,Hq,Dh,Tk]；Q@Kᵀ 收缩 Dh → [B,Hq,T,Tk]。先 matmul 再 float（不是先 FP32 matmul），除 sqrt(Dh) 控制方差。
            scores = (xq @ xk.transpose(-2, -1)).float() / math.sqrt(self.head_dim)
            # STUDY: 最后 T 个 key 是本轮 token，向其加上 [T,T] 上三角 -inf；历史 S 个 key 可见，避免未来信息泄露。
            if self.is_causal: scores[:, :, :, -seq_len:] += torch.full((seq_len, seq_len), float("-inf"), device=scores.device).triu(1)
            # STUDY: [B,Tk]→[B,1,1,Tk] 广播 head/query 轴；0 加 -1e9、1 加0。全遮蔽/低精度边界需实测。
            if attention_mask is not None: scores += (1.0 - attention_mask.to(scores.dtype).unsqueeze(1).unsqueeze(2)) * -1e9
            # STUDY: 沿 Tk 归一化；weights [B,Hq,T,Tk] 转 Q dtype，再 @V 收缩 Tk → [B,Hq,T,Dh]。
            output = self.attn_dropout(F.softmax(scores, dim=-1).type_as(xq)) @ xv
        # STUDY: [B,Hq,T,Dh]→[B,T,Hq,Dh]→[B,T,Hq*Dh]，先交换轴再合并；reshape 可能复制。
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
        # STUDY: 输出线性层回 [B,T,D]，残差 dropout 在训练时生效。
        output = self.resid_dropout(self.o_proj(output))
        return output, past_kv

# STUDY: SwiGLU：gate/up [B,T,D]→[B,T,I]，SiLU(gate)*up（逐元素）后 down 回 [B,T,D]；O(B T D I)，逐 token 独立。
class FeedForward(nn.Module):
    # STUDY: 创建 gate/up [I,D] 与 down [D,I]；I 取传入值或 config.intermediate_size。
    def __init__(self, config: MiniMindConfig, intermediate_size: int = None):
        super().__init__()
        intermediate_size = intermediate_size or config.intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    # STUDY: 输入 x [B,T,D]（专家路径也可为 [Ni,D]），返回同形；gate/up 线性映射到 I，再逐元素门控、down 回 D。
    def forward(self, x):
        # STUDY: 两路投影同形 [B,T,I]；门控非线性乘 up 而非矩阵乘，再 down [B,T,D]；梯度流过 gate/up/down。
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

# STUDY: 稀疏 MoE：每 token 路由 E 个 expert 中的 K 个，概率加权求和；训练额外 load-balancing loss。
class MOEFeedForward(nn.Module):
    # STUDY: 建立 router [E,D] 和 E 个独立 FeedForward expert；每 token 激活 K 个，所有专家参数仍需存储。
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = nn.ModuleList([FeedForward(config, intermediate_size=config.moe_intermediate_size) for _ in range(config.num_experts)])
        self.act_fn = ACT2FN[config.hidden_act]

    # STUDY: 输入 [B,T,D]，按 token flatten 路由到专家后累加恢复 [B,T,D]；训练时写入 aux_loss 标量。
    def forward(self, x):
        batch_size, seq_len, hidden_dim = x.shape
        # STUDY: [B,T,D]→[N=B*T,D]，token 作为路由单位；view 要求相容布局。
        x_flat = x.view(-1, hidden_dim)
        # STUDY: gate logits [N,E]，沿 E 做 softmax，得到每 token 专家概率。
        scores = F.softmax(self.gate(x_flat), dim=-1)
        # STUDY: 沿 E 选择 K 个专家，权重与索引均 [N,K]；索引离散不直接可微。
        topk_weight, topk_idx = torch.topk(scores, k=self.config.num_experts_per_tok, dim=-1, sorted=False)
        if self.config.norm_topk_prob:
            if self.config.num_experts_per_tok > 1: 
                # STUDY: [N,K] / [N,1] 广播，选中专家概率重新归一化；epsilon 防止除零。
                topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
            else:
                # STUDY: 对输入 detach 避免该支路梯度回 x，但 gate 参数仍有梯度；取 top1 [N,1]。
                top1 = torch.topk(F.softmax(self.gate(x_flat.detach()), dim=-1), k=1, dim=-1, sorted=False)[0]
                # STUDY: straight-through：前向恒为1，反向保留 top1 梯度；硬路由的近似，不是普通 argmax 可微。
                topk_weight = top1 - top1.detach() + 1.0 # k=1: 1.0 forward on purpose, gradient via straight-through
        # STUDY: 初始化 [N,D] 聚合缓冲，每个 token 可能被多个 expert 累加。
        y = torch.zeros_like(x_flat)
        for i, expert in enumerate(self.experts):
            # STUDY: 布尔 [N,K]，标明哪个 token 的哪次路由指向当前 expert。
            mask = (topk_idx == i)
            if mask.any():
                # STUDY: 沿 K 做 any → [N]，nonzero/flatten → [Ni]，索引该专家的 token。
                token_idx = mask.any(dim=-1).nonzero().flatten()
                # STUDY: 取 Ni 个选中权重 → [Ni,1]，广播 expert 输出的 D 轴。
                weight = topk_weight[mask].view(-1, 1)
                # STUDY: expert(x_flat[token_idx]) [Ni,D] × weight [Ni,1]；按原 token 索引累加 [N,D]，维持路由的 token 顺序。
                y.index_add_(0, token_idx, (expert(x_flat[token_idx]) * weight).to(y.dtype))
            elif self.training:
                # STUDY: 空 expert 的零值依赖保持参数在训练图中；对 DDP unused parameter 有意义，不增加数值输出。
                y[0, 0] += 0 * sum(p.sum() for p in expert.parameters())
        if self.training and self.config.router_aux_loss_coef > 0:
            # STUDY: [N,K]→[N,K,E]，沿 N 平均得到 [K,E]；表示每个 slot 的专家负载。
            load = F.one_hot(topk_idx, self.config.num_experts).float().mean(0)
            # STUDY: scores.mean(0) [E] 广播 [K,E]，负载×概率求和并缩放；标量辅助梯度用于均衡专家。
            self.aux_loss = (load * scores.mean(0)).sum() * self.config.num_experts * self.config.router_aux_loss_coef
        else:
            self.aux_loss = scores.new_zeros(1).squeeze()
        # STUDY: [N,D]→[B,T,D]，恢复残差需要的 token 布局。
        return y.view(batch_size, seq_len, hidden_dim)

# STUDY: 单层 decoder：RMSNorm→attention→残差→RMSNorm→FFN/MoE→残差；cache 仅来自 attention。
class MiniMindBlock(nn.Module):
    # STUDY: 构造一个 decoder 层：两个 RMSNorm、Attention 和 dense/MoE MLP；layer_id 用于结构定位。
    def __init__(self, layer_id: int, config: MiniMindConfig):
        super().__init__()
        self.self_attn = Attention(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = FeedForward(config) if not config.use_moe else MOEFeedForward(config)

    # STUDY: hidden_states [B,T,D]；两个残差均同形；present KV 形状见 Attention.forward。
    def forward(self, hidden_states, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        # STUDY: 保留 pre-norm 前的输入用于残差；不应误把 norm 后张量加回。
        residual = hidden_states
        hidden_states, present_key_value = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings,
            past_key_value, use_cache, attention_mask
        )
        # STUDY: attention 输出 [B,T,D] + 残差，原地操作；梯度经恒等路径回传。
        hidden_states += residual
        # STUDY: FFN/MoE 输出 [B,T,D] 与 residual 相加，保留 token/hidden 轴。
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, present_key_value

# STUDY: 主干模型：ID→embedding→位置表切片→逐层 block→最终 RMSNorm；返回 hidden/cache/aux_loss。
class MiniMindModel(nn.Module):
    # STUDY: 构造 embedding、L 个 block、最终 norm 与非持久 RoPE buffers；词表 ID、D、L 和位置范围由 config 决定。
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config
        self.vocab_size, self.num_hidden_layers = config.vocab_size, config.num_hidden_layers
        # STUDY: 词表参数 [V,D]；input_ids int64 [B,T] 查表得到 [B,T,D]。
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([MiniMindBlock(l, config) for l in range(self.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        freqs_cos, freqs_sin = precompute_freqs_cis(dim=config.head_dim, end=config.max_position_embeddings, rope_base=config.rope_theta, rope_scaling=config.rope_scaling)
        # STUDY: 位置表不参与优化器；persistent=False 不写入 state_dict，随 model.to(device) 移动。
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        # STUDY: 位置表不参与优化器；persistent=False 不写入 state_dict，随 model.to(device) 移动。
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    # STUDY: 输入 [B,T]；past 为 L 层 (K,V) 或 None，输出 [B,T,D]、L 个 present、标量 aux_loss。
    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, **kwargs):
        batch_size, seq_length = input_ids.shape
        if hasattr(past_key_values, 'layers'): past_key_values = None
        past_key_values = past_key_values or [None] * len(self.layers)
        # STUDY: 从第0层 KV 的序列轴取 S，后续所有层位置同步；无历史从0开始。
        start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0
        # STUDY: [B,T] int64 → [B,T,D] float；训练 dropout。
        hidden_states = self.dropout(self.embed_tokens(input_ids))
        # Recompute RoPE buffers lost during meta-device init (transformers>=5.x)
        if self.freqs_cos[0, 0] == 0:
            freqs_cos, freqs_sin = precompute_freqs_cis(dim=self.config.head_dim, end=self.config.max_position_embeddings, rope_base=self.config.rope_theta, rope_scaling=self.config.rope_scaling)
            self.freqs_cos, self.freqs_sin = freqs_cos.to(hidden_states.device), freqs_sin.to(hidden_states.device)
        # STUDY: 位置表 [max_pos,Dh] 截取 [S:S+T]→[T,Dh]；必须不越界。
        position_embeddings = (self.freqs_cos[start_pos:start_pos + seq_length], self.freqs_sin[start_pos:start_pos + seq_length])
        presents = []
        # STUDY: 逐层串行，每层 hidden [B,T,D]，独立 KV；不是对 layer 轴并行。
        for layer, past_key_value in zip(self.layers, past_key_values):
            hidden_states, present = layer(
                hidden_states,
                position_embeddings,
                past_key_value=past_key_value,
                use_cache=use_cache,
                attention_mask=attention_mask
            )
            presents.append(present)
        hidden_states = self.norm(hidden_states)
        # STUDY: MoE 层标量求和；dense 返回同 device/dtype 的0，trainer 决定加入总 loss。
        aux_loss = sum([l.mlp.aux_loss for l in self.layers if isinstance(l.mlp, MOEFeedForward)], hidden_states.new_zeros(1).squeeze())
        return hidden_states, presents, aux_loss

# STUDY: 训练/生成接口：主干 hidden→词表 logits；labels 存在才算 CE；返回含 loss/aux/cache 的对象。
class MiniMindForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = MiniMindConfig
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    # STUDY: 构造主干和 LM head [V,D]，可绑定词嵌入权重，再由 Transformers post_init 完成初始化流程。
    def __init__(self, config: MiniMindConfig = None):
        self.config = config or MiniMindConfig()
        super().__init__(self.config)
        self.model = MiniMindModel(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        # STUDY: embedding 与 head [V,D] 共享同一参数；参数统计不可重复计算。
        if self.config.tie_word_embeddings: self.model.embed_tokens.weight = self.lm_head.weight
        self.post_init()

    # STUDY: input_ids/labels [B,T]；全 logits [B,T,V]；logits_to_keep 用于生成或 logprob 提取，训练标签时必须保持对齐。
    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, logits_to_keep=0, labels=None, **kwargs):
        hidden_states, past_key_values, aux_loss = self.model(input_ids, attention_mask, past_key_values, use_cache, **kwargs)
        # STUDY: 仅保留最后 n 个 hidden 位置降低 LM head 开销；n=0 切片从0开始即全序列。
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        # STUDY: [B,T',D] @ [D,V] → [B,T',V]，最后轴类别分数，不是概率。
        logits = self.lm_head(hidden_states[:, slice_indices, :])
        loss = None
        if labels is not None:
            # STUDY: logits [B,T,V]→[B,T-1,V]；labels [B,T]→[B,T-1]，当前位置预测下一 token；contiguous 便于后续 view，可能复制。
            x, y = logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()
            # STUDY: view 合并 B/T：[B(T-1),V] 与 [B(T-1)]；ignore_index=-100，按有效目标平均；全忽略可能 NaN。
            loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)
        return MoeCausalLMOutputWithPast(loss=loss, aux_loss=aux_loss, logits=logits, past_key_values=past_key_values, hidden_states=hidden_states)
    
    # https://github.com/jingyaogong/minimind/discussions/611
    @torch.inference_mode()
    # STUDY: 自回归循环：prefill 整段 → 只输入未缓存 token → logits 采样 → 追加 token → EOS/上限停止。no grad，缓存仍占显存；temperature 必须正且有限。
    def generate(self, inputs=None, attention_mask=None, max_new_tokens=8192, temperature=0.85, top_p=0.85, top_k=50, eos_token_id=2, streamer=None, use_cache=True, num_return_sequences=1, do_sample=True, repetition_penalty=1.0, **kwargs):
        if do_sample and not 0 < temperature < math.inf: raise ValueError("Sampling temperature must be finite and positive")
        # STUDY: [B,T]→[B*num_return_sequences,T]；repeat 是整 batch 复制，注意与 repeat_interleave 的顺序差异。
        input_ids = kwargs.pop("input_ids", inputs).repeat(num_return_sequences, 1)
        attention_mask = attention_mask.repeat(num_return_sequences, 1) if attention_mask is not None else None
        past_key_values = kwargs.pop("past_key_values", None)
        # STUDY: 每条序列独立完成状态 [B'] bool；循环停止条件为所有序列完成或上限。
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        if streamer: streamer.put(input_ids.cpu())
        for _ in range(max_new_tokens):
            # STUDY: 缓存序列长度 S；下次仅计算 input_ids[:,S:]，避免重复 prefill。
            past_len = past_key_values[0][0].shape[1] if past_key_values else 0
            # STUDY: 输入未缓存段 [B',Tnew]，沿序列轴切片；cache 加速 decode。
            outputs = self.forward(input_ids[:, past_len:], attention_mask, past_key_values, use_cache=use_cache, **kwargs)
            # STUDY: 生成后为下一 token 扩展 mask [B',T]→[B',T+1]。
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones(attention_mask.shape[0], 1)], -1) if attention_mask is not None else None
            # STUDY: 选最后一个 query [B',V]；温度缩放 logits 仅用于采样。
            logits = outputs.logits[:, -1] / temperature if do_sample else outputs.logits[:, -1]
            if repetition_penalty != 1.0:
                for i in range(input_ids.shape[0]):
                    seen = torch.unique(input_ids[i]); score = logits[i, seen]; logits[i, seen] = torch.where(score > 0, score / repetition_penalty, score * repetition_penalty)
            if do_sample and top_k > 0:
                # STUDY: 按最后轴保留 top-k 候选，其他 -inf；k 不应超过 V。
                logits[logits < torch.topk(logits, top_k)[0][..., -1, None]] = -float('inf')
            if do_sample and top_p < 1.0:
                # STUDY: 按 V 轴排序，同时保留原词表索引；为 top-p 累计概率做准备。
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                # STUDY: 按概率降序累积，阈值以上候选屏蔽；后续移位保留跨阈值的第一个 token。
                mask = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > top_p
                logits[mask.scatter(1, sorted_indices, F.pad(mask[..., :-1], (1, 0)))] = -float('inf')
            # STUDY: 从 [B',V] 分布采 1 个 ID，或 argmax；输出 [B',1]。
            next_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1) if do_sample else torch.argmax(logits, dim=-1, keepdim=True)
            if eos_token_id is not None: next_token = torch.where(finished.unsqueeze(-1), next_token.new_full((next_token.shape[0], 1), eos_token_id), next_token)
            # STUDY: 沿序列轴追加一个 ID [B',T+1]；不更新模型参数。
            input_ids = torch.cat([input_ids, next_token], dim=-1)
            past_key_values = outputs.past_key_values if use_cache else None
            if streamer: streamer.put(next_token.cpu())
            if eos_token_id is not None:
                # STUDY: [B',1] squeeze→[B']，EOS 标志按序列累积。
                finished |= next_token.squeeze(-1).eq(eos_token_id)
                if finished.all(): break
        if streamer: streamer.end()
        if kwargs.get("return_kv"): return {'generated_ids': input_ids, 'past_kv': past_key_values}
        return input_ids