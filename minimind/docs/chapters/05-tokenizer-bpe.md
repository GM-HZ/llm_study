# 第05章：Tokenizer、BPE 与词表训练

> 状态：课程正文、配套实验代码及验收条件已编写；本次新增运行路径待本地验证。代码来源是固定 MiniMind 上游的学习注释版与独立教学参考实现，二者不混淆。

## 1. 问题与学习目标

LLM 的输入输出不是字符串，而是离散 token ID。词表和 chat template 一旦改变，原来的 embedding 与 LM head 的行语义就可能错位。

前置知识：字符串、UTF-8 字节、频次统计与映射字典。

## 2. 直觉、数学与手算

BPE 反复统计相邻符号对并合并最频繁 pair。示例 low/lower/low/lowest，(l,o) 与 (o,w) 同频，按确定性规则先合并 l+o→lo，再 lo+w→low；分词长度缩短而拼接可还原。真实 byte-level BPE 以字节映射和预分词规则起步。

## 3. 最小代码与数据契约

以下片段用于理解局部操作，需结合本章完整实验运行。未定义的变量由完整实验或模型训练上下文提供。

```python
from examples.course_labs import bpe_merge
rules, tokens = bpe_merge(['low','lower','low','lowest'], 2)
print(rules, tokens)
```

## 4. 真实源码定位

- [`trainer/train_tokenizer.py`](../../study/trainer/train_tokenizer.py)：get_texts → train_tokenizer → eval_tokenizer。原始对照：[upstream](../../upstream/trainer/train_tokenizer.py)。
- [`model/tokenizer.json`](../../study/model/tokenizer.json)：固定词表、merges 与 decoder。原始对照：[upstream](../../upstream/model/tokenizer.json)。
- [`model/tokenizer_config.json`](../../study/model/tokenizer_config.json)：BOS/EOS/pad、特殊标记和 chat template。原始对照：[upstream](../../upstream/model/tokenizer_config.json)。

## 5. 工程实现与边界

区分 tokenizers 的统计训练与 LLM 的梯度训练。vocab_size 是目标上限而非保证小语料填满；新增 token 后必须同步模型 V 和权重。工具、角色、think 标记不能随意拆分。多语言字符/token 比不同，不应等同语义质量；需验证 decode、模板、特殊 token ID 和字节流解码。

## 6. 本地实验与验收

```bash
# 从 llm_study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 5
```

完整实现：[examples/course_labs.py](../../examples/course_labs.py) 中的 `lab05`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab05 验证合并及文本还原；真实 tokenizer stage 会输出独立 model_learn_tokenizer，不覆盖固定 tokenizer。

## 7. 专家进阶与独立练习

用同一份中英文语料对比字符/字节/token 数和未知符号，记录训练数据及 merges；解释 tokenizer 与模型参数量/序列长度的关系。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
