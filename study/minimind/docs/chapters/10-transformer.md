# 第10章：Decoder-only Transformer 完整结构

> V2：正文、数学参考与实验已升级，当前版本待本地运行验证。手算为理论预期；真实结果以命令输出为准。独立教学实现与固定 MiniMind 上游区分。

## 1. 问题与学习目标

把独立算子连接为端到端语言模型；掌握残差、层重复、共享权重和 logits 的位置。

前置知识：第07–09章。

## 2. 直觉、数学与手算

x₀=Embedding(ids)，u=x+Attn(Norm(x))，x'=u+FFN(Norm(u))；重复 L 层。logits=Norm(x_L)W_vocab^T，形状[B,T,V]。若 V=16,D=32，tied head 与 embedding 共用512个参数，而非1024。

## 3. 从手算到具体实现

配套源码：[model_architecture.py](../../examples/model_architecture.py)。下方 Python 片段展示局部计算，完整导入和可执行上下文见该文件。

### 从 ID 到 logits 的逐层形状和参数账本

教学配置 V=16,D=32,L=2,Hq=4,Hkv=2,Dh=8,I=64；输入 [1,4]。

| 步骤 | 实际 shape |
|---|---|
| Embedding | [1,4,32] |
| Q/K/V 投影并拆头 | Q [1,4,4,8]；K/V [1,2,4,8]（head轴在前） |
| attention scores | [1,4,4,4] |
| 合头/output projection | [1,4,32] |
| gate/up、down | [1,4,64] → [1,4,32] |
| 残差、final norm | [1,4,32] |
| LM head | [1,4,16] |

每层 Q/O 权重各 D²，K/V 各 D²/2，合计3D²；三张 FFN 各2D²，合计6D²；两个 RMS weight 共2D。两层为2×(9×1024+64)=18560；共享 embedding/head=512；final norm=32；总计19104参数。lab10 用 parameters() 计数验证，且改变最后 token 时更早 logits 不变。

```python
model: TinyLM = TinyLM(vocabulary_size=16, hidden_dimension=32, num_layers=2)
input_ids: torch.Tensor = torch.tensor([[1,3,4,2]])
logits: torch.Tensor = model(input_ids)
```

实际 MiniMind 的 Q/K norm、RoPE 默认配置、缓存和 MoE 与本教学模型不同；不要加载互不兼容 checkpoint。完整源码 [MiniMindBlock](../../study/model/model_minimind.py) 与 [真实 smoke](../../examples/minimind_smoke.py) 是下一层验证。

## 4. 真实源码定位

- [`model/model_minimind.py`](../../study/model/model_minimind.py)：MiniMindConfig → MiniMindForCausalLM → MiniMindModel → MiniMindBlock。原始对照：[upstream](../../upstream/model/model_minimind.py)。
- [`model/model_minimind.py`](../../study/model/model_minimind.py)：lm_head、weight tying、MoeCausalLMOutputWithPast。原始对照：[upstream](../../upstream/model/model_minimind.py)。

## 结构导航

见 [架构图](../architecture.md) 与 [张量契约](../tensor-shapes.md)，按 embedding → block×L → norm → LM head 逐个追踪。

## 5. 工程实现与边界

pre-norm 在子层前归一化，残差必须同形。模型返回 logits 而非直接返回 token；训练通过 labels 算 loss，推理选择最后位置采样。教学 TinyLM 缺少上游 Q/K RMSNorm、MoE、持久 cache 等细节，不可直接加载 MiniMind 权重。真实 smoke 使用原版类。

## 6. 本地实验与验收

```bash
# 从 llm_study/study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 10
```

完整实现：[examples/model_architecture.py](../../examples/model_architecture.py) 中的 `lab10`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab10 改最后一个 token，验证更早 logits 不变；运行 python -m examples.minimind_smoke 检查真实模型。

## 7. 专家进阶与独立练习

逐层记录参数量、激活、attention/FFN FLOPs；研究增加深度和宽度的不同瓶颈。

**练习与答案。** 若教学模型 L=1、其他不变，参数=512+9280+32=9824。为何 LM head 不再计512？F.linear 直接使用 embedding.weight，是真正共享参数。验收：独立画出残差两支并指出 CE 在模型外部的教学入口和上游模型内部的区别。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
