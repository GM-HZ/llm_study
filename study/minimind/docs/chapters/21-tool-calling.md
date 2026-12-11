# 第21章：Tool Calling、结构化输出与工具评测

> V2：正文、数学参考与实验已升级，当前版本待本地运行验证。手算为理论预期；真实结果以命令输出为准。独立教学实现与固定 MiniMind 上游区分。

## 1. 问题与学习目标

工具调用不是语言模型天然执行外部代码，而是模型生成结构化意图，宿主校验、执行并返回 observation。

前置知识：JSON、schema、Tokenizer chat template、角色。

## 2. 直觉、数学与手算

一次工具调用成功可以分解为格式合法、工具名正确、参数正确、执行成功、结果使用正确。例 name=add，args={a:2,b:3}→result=5；仅输出自然语言“我已调用”不是执行成功。

## 3. 从手算到具体实现

配套源码：[post_training.py](../../examples/post_training.py)。下方 Python 片段展示局部计算，完整导入和可执行上下文见该文件。

### 可验证的工具调用，而不是文字承诺

模型输出 JSON {"name":"add","arguments":{"a":2,"b":3}}，宿主必须解析、校验工具名白名单、字段集合、精确整数类型与范围，再执行加法，返回 observation {"result":5}。Python bool 是 int 的子类，因此不能只用 isinstance(value,int) 接受 true；教学实验严格使用 type(value) is int，限制绝对值避免无界操作。

| 输入 | 预期 |
|---|---|
| add(a=2,b=3) | result=5 |
| 未知工具 | 拒绝 |
| a=true | 拒绝 |
| a=1000001 | 拒绝 |
| 非法 JSON | 拒绝 |

```python
serialized_call: str = '{"name":"add","arguments":{"a":2,"b":3}}'
observation: dict[str,int] = call_add(serialized_call)
```

模型训练侧需要 schema、模板、assistant 调用和 tool response 的角色边界；lab21 是解析/执行数学环境，不验证真实模型能生成正确 JSON。真实 MiniMind 的工具格式与训练/评测入口位于 tokenizer_config、train_agent、eval_toolcall；第22章使用受控模型动作和环境形成实际轨迹。

## 4. 真实源码定位

- [`model/tokenizer_config.json`](../../study/model/tokenizer_config.json)：tool_call / tool_response 与 chat template。原始对照：[upstream](../../upstream/model/tokenizer_config.json)。
- [`trainer/train_agent.py`](../../study/trainer/train_agent.py)：parse_tool_calls、execute_tool、CHECK_ARGS。原始对照：[upstream](../../upstream/trainer/train_agent.py)。
- [`scripts/eval_toolcall.py`](../../study/scripts/eval_toolcall.py)：run_case、parse_tool_call_from_text、generate / chat_api。原始对照：[upstream](../../upstream/scripts/eval_toolcall.py)。

## 5. 工程实现与边界

结构化 schema 约束输出类型、范围和必填字段；必须由宿主做 allowlist、参数校验、权限和副作用管理。SFT 训练工具调用格式不保证真实执行成功；工具返回作为上下文，模型不应伪造 observation。上游工具环境多为 mock，不等价外部实时服务。

## 6. 本地实验与验收

```bash
# 从 llm_study/study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 21
```

完整实现：[examples/post_training.py](../../examples/post_training.py) 中的 `lab21`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab21 验证合法调用及非法名/类型拒绝；本地用实际 eval_toolcall 评估结构解析与多轮完成率。

## 7. 专家进阶与独立练习

建立工具任务 EVAL：schema 合法率、选工具准确率、参数准确率、执行成功率、任务成功率与成本。

**练习与答案。** 模型输出“我已经加好了”但没有合法调用，执行成功率应为0，而不是认为任务完成。若 JSON 正确但 tool 返回错误，区分格式、参数、执行、最终回答各项指标。验收：实现白名单和负例测试，不执行任意字符串。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
