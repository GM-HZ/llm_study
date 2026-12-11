# 真实模型张量契约：从 Token 到 Loss

基线：[model_minimind.py](../upstream/model/model_minimind.py)。以下符号针对实际布局，和教材常见的 [B,H,T,Dh] 需要区分。

## 1. 符号与默认配置

B=batch，T=当前输入序列长度，S=历史 KV 长度，Tk=S+T，D=hidden_size，L=layer 数，V=vocab size，Hq=query heads，Hkv=KV heads，Dh=head_dim，I=FFN intermediate size，E=专家数，K=每 token 专家数。默认 D=768, Hq=8, Hkv=4, Dh=96, V=6400, L=8, I=2432。默认 D=Hq×Dh；若配置单独 head_dim，投影宽度仍由 heads×Dh 决定。GQA 要求 Hq 是 Hkv 的整数倍，即 Hq % Hkv == 0；RoPE 要求 Dh 为偶数。

## 2. 主数据流

| 源码 | 输入 → 输出 | 为什么 |
|---|---|---|
| PretrainDataset.__getitem__ | text → input_ids/labels [T] int64 | 定长 batch；pad 标签设为 -100 |
| DataLoader | [T] → [B,T] | 叠加 batch 轴 |
| embed_tokens | [B,T] → [B,T,D] | ID 查词向量表 [V,D] |
| RMSNorm | [B,T,D] → [B,T,D] | 最后一轴均方根归一化；FP32 中间计算，回原 dtype |
| MiniMindBlock | [B,T,D] → [B,T,D] | attention 和 FFN 后残差需要同形 |
| final norm / lm_head | [B,T,D] → [B,T,V] | 每个位置对词表给出 logits；生成时可能仅保留部分位置 |
| logits/labels shift | [B,T,V] → [B,T-1,V]，labels [B,T] → [B,T-1] | 当前 token 预测下一 token |
| contiguous/view | [B,T-1,V] → [B(T-1),V]，labels → [B(T-1)] | CE 接受每行一个类别分布与目标 ID |
| cross_entropy | logits + labels → scalar | 沿 V 计算 log-softmax，按非 -100 目标平均 |

T 至少为2，label 必须为词表 ID 或 -100。若所有目标均被忽略，默认 mean 可能产生 NaN；应在数据检查中识别。训练时使用完整 logits，不能任意设置 logits_to_keep 导致移位不匹配。

## 3. GQA 与 RoPE

| Attention.forward 内操作 | 形状变化及语义 |
|---|---|
| q_proj / k_proj / v_proj | x [B,T,D] → Q [B,T,Hq×Dh]，K/V [B,T,Hkv×Dh] |
| view | Q [B,T,Hq,Dh]，K/V [B,T,Hkv,Dh]；拆最后的投影轴 |
| q_norm / k_norm | shape 不变；沿 Dh 归一化 |
| freqs_cos / freqs_sin | 位置表 [max_position_embeddings,Dh] → [T,Dh]，位置从 S 开始 |
| apply_rotary_pos_emb | cos/sin unsqueeze(1): [T,1,Dh]，广播 batch/head，Q/K 原 shape；rotate_half 将后半/前半特征配对旋转 |
| cat KV cache | K/V [B,S,Hkv,Dh] + [B,T,Hkv,Dh] → [B,Tk,Hkv,Dh]；沿序列轴拼接，缓存保存这个较小布局 |
| repeat_kv | [B,Tk,Hkv,Dh] → [B,Tk,Hkv,n_rep,Dh] → [B,Tk,Hq,Dh]，n_rep=Hq/Hkv；同一 KV head 供一组 Q heads 使用 |
| transpose(1,2) | Q [B,Hq,T,Dh]；K/V [B,Hq,Tk,Dh]；将 head 与序列轴交换以批量矩阵乘 |
| QK^T | [B,Hq,T,Dh] @ [B,Hq,Dh,Tk] → [B,Hq,T,Tk]，收缩 Dh |
| scaling/mask | scores shape 不变；除 sqrt(Dh)，因果 mask 遮住未来 key；历史 key 不遮。attention_mask 由 [B,Tk] 扩为 [B,1,1,Tk]，1 可见，0 被加大负数 |
| softmax | 沿 Tk 归一化；显式路径再转 Q dtype |
| weights @ V | [B,Hq,T,Tk] @ [B,Hq,Tk,Dh] → [B,Hq,T,Dh]，收缩 Tk |
| transpose + reshape | [B,Hq,T,Dh] → [B,T,Hq,Dh] → [B,T,Hq×Dh]；按 token 合并头 |
| o_proj | [B,T,Hq×Dh] → [B,T,D]，允许残差相加 |

手算形状：B=2,T=3,S=0,D=8,Hq=2,Hkv=1,Dh=4。Q=[2,3,2,4]，K/V=[2,3,1,4]；重复 KV 后 [2,3,2,4]；scores=[2,2,3,3]；输出=[2,3,8]。若 decode 一次 T=1,S=3，则缓存 [2,4,1,4]，scores=[2,2,1,4]，输出 [2,1,8]。

显式路径中上游是先低精度 matmul 再 .float()，不等同于教学示例先转 FP32 再 matmul。SDPA 路径内部实现依 backend；transpose 通常改变 stride 而不拷贝，expand 用广播视图但随后的 reshape 可能实际物化重复 KV。缓存 cat 可能分配新内存；并非 paged KV cache。关注 O(B·Hq·T·Tk·Dh) 算量与显式 scores 空间 O(B·Hq·T·Tk)。

## 4. FFN 与 MoE

Dense FFN：x [B,T,D]，gate_proj/up_proj 各输出 [B,T,I]，SiLU(gate) * up 是逐元素乘法（不是矩阵乘）；down_proj 输出 [B,T,D]。

MoE：flatten x→[N,D]，N=B×T；gate logits/scores [N,E]，softmax 沿专家轴，topk_weight/idx [N,K]；按专家 mask 选 token，expert 输出按 routing 权重缩放，index_add_ 沿 token 轴累加至 [N,D]，reshape 回 [B,T,D]。top-1 且 norm_topk_prob 时用直通技巧，使前向权重为 1、仍有路由梯度；aux_loss 用负载/平均概率缓解专家失衡。实际负载、梯度及空专家路径应独立测试。

## 5. 进阶检查清单

每次修改 attention 或 loss 都验证：shape 与轴顺序、padding/causal mask、未来 token 不影响过去 logits、cache 前后数值对齐、有限梯度、训练/推理 dtype 与显存差异、不同 context length。GQA 分组、MoE 路由和 DDP 分片不可仅凭 shape 判定正确。
