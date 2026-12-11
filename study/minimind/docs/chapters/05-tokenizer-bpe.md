# 第05章：Tokenizer、BPE 与词表训练

> V2：正文、数学参考与实验已升级，当前版本待本地运行验证。手算为理论预期；真实结果以命令输出为准。独立教学实现与固定 MiniMind 上游区分。

## 1. 问题与学习目标

LLM 的输入输出不是字符串，而是离散 token ID。词表和 chat template 一旦改变，原来的 embedding 与 LM head 的行语义就可能错位。

前置知识：字符串、UTF-8 字节、频次统计与映射字典。

## 2. 直觉、数学与手算

BPE 反复统计相邻符号对并合并最频繁 pair。示例 low/lower/low/lowest，(l,o) 与 (o,w) 同频，按确定性规则先合并 l+o→lo，再 lo+w→low；分词长度缩短而拼接可还原。真实 byte-level BPE 以字节映射和预分词规则起步。

## 3. 从手算到具体实现

配套源码：[data_processing.py](../../examples/data_processing.py)。下方 Python 片段展示局部计算，完整导入和可执行上下文见该文件。

### 两轮合并和词表映射

初始字符序列为 l o w、l o w e r、l o w、l o w e s t。相邻 pair (l,o)、(o,w) 各出现4次，(w,e) 出现2次。规定同频按字典序，第一轮选 (l,o)；所有非重叠出现合并成 lo。第二轮 (lo,w) 出现4次，得到 low。最终文档 tokens：[low]、[low,e,r]、[low]、[low,e,s,t]。

教学词表按排序得到 e→0、low→1、r→2、s→3、t→4；ID 列表为 [1]、[1,0,2]、[1]、[1,0,3,4]。decode 根据逆词表拼回原字符串。这个小词表不是 MiniMind 训练词表，未保留未出现字符的完整字节映射。

```python
corpus: list[str] = ["low", "lower", "low", "lowest"]
merge_rules, tokenized_documents = bpe_merge(corpus, 2)
```

真实固定 tokenizer 通过 `python -m examples.tokenizer_dataset_smoke --source study` 查看中英混合文本 ID、decode 与 Dataset 标签（需本地 transformers/datasets）。重新训练词表可用原 stage tokenizer 独立输出，不替换已有权重的 ID 映射。

## 4. 真实源码定位

- [`trainer/train_tokenizer.py`](../../study/trainer/train_tokenizer.py)：get_texts → train_tokenizer → eval_tokenizer。原始对照：[upstream](../../upstream/trainer/train_tokenizer.py)。
- [`model/tokenizer.json`](../../study/model/tokenizer.json)：固定词表、merges 与 decoder。原始对照：[upstream](../../upstream/model/tokenizer.json)。
- [`model/tokenizer_config.json`](../../study/model/tokenizer_config.json)：BOS/EOS/pad、特殊标记和 chat template。原始对照：[upstream](../../upstream/model/tokenizer_config.json)。

## 5. 工程实现与边界

区分 tokenizers 的统计训练与 LLM 的梯度训练。vocab_size 是目标上限而非保证小语料填满；新增 token 后必须同步模型 V 和权重。工具、角色、think 标记不能随意拆分。多语言字符/token 比不同，不应等同语义质量；需验证 decode、模板、特殊 token ID 和字节流解码。

## 6. 本地实验与验收

```bash
# 从 llm_study/study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 5
```

完整实现：[examples/data_processing.py](../../examples/data_processing.py) 中的 `lab05`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab05 验证合并及文本还原；真实 tokenizer stage 会输出独立 model_learn_tokenizer，不覆盖固定 tokenizer。

## 7. 专家进阶与独立练习

用同一份中英文语料对比字符/字节/token 数和未知符号，记录训练数据及 merges；解释 tokenizer 与模型参数量/序列长度的关系。

**练习与答案。** 同一语料若先合并 (o,w)，第一步变成 l ow，下一步可得到 low；平局规则会影响中间 merges 和更一般语料最终分词。为什么不能换词表直接加载模型？embedding/head 的每一行对应固定 ID，换映射会改变词义。验收：独立完成两次合并和 encode/decode，并区分字符级教学与 byte-level BPE。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
