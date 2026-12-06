# 第21章：Tool Calling、结构化输出与工具评测

> 状态：课程正文、配套实验代码及验收条件已编写；本次新增运行路径待本地验证。代码来源是固定 MiniMind 上游的学习注释版与独立教学参考实现，二者不混淆。

## 1. 问题与学习目标

工具调用不是语言模型天然执行外部代码，而是模型生成结构化意图，宿主校验、执行并返回 observation。

前置知识：JSON、schema、Tokenizer chat template、角色。

## 2. 直觉、数学与手算

一次工具调用成功可以分解为格式合法、工具名正确、参数正确、执行成功、结果使用正确。例 name=add，args={a:2,b:3}→result=5；仅输出自然语言“我已调用”不是执行成功。

## 3. 最小代码与数据契约

以下片段用于理解局部操作，需结合本章完整实验运行。未定义的变量由完整实验或模型训练上下文提供。

```python
from examples.course_labs import call_add
result = call_add('{"name":"add","arguments":{"a":2,"b":3}}')
# 只能执行白名单 add；无任意 eval。
```

## 4. 真实源码定位

- [`model/tokenizer_config.json`](../../study/model/tokenizer_config.json)：tool_call / tool_response 与 chat template。原始对照：[upstream](../../upstream/model/tokenizer_config.json)。
- [`trainer/train_agent.py`](../../study/trainer/train_agent.py)：parse_tool_calls、execute_tool、CHECK_ARGS。原始对照：[upstream](../../upstream/trainer/train_agent.py)。
- [`scripts/eval_toolcall.py`](../../study/scripts/eval_toolcall.py)：run_case、parse_tool_call_from_text、generate / chat_api。原始对照：[upstream](../../upstream/scripts/eval_toolcall.py)。

## 5. 工程实现与边界

结构化 schema 约束输出类型、范围和必填字段；必须由宿主做 allowlist、参数校验、权限和副作用管理。SFT 训练工具调用格式不保证真实执行成功；工具返回作为上下文，模型不应伪造 observation。上游工具环境多为 mock，不等价外部实时服务。

## 6. 本地实验与验收

```bash
# 从 llm_study/minimind/ 执行，需已安装适配本机的 PyTorch
python -m examples.course_labs --chapter 21
```

完整实现：[examples/course_labs.py](../../examples/course_labs.py) 中的 `lab21`。它使用合成输入并通过数值/shape/行为断言验证局部原理，不代表真实训练质量或上游完整路径已经通过。

lab21 验证合法调用及非法名/类型拒绝；本地用实际 eval_toolcall 评估结构解析与多轮完成率。

## 7. 专家进阶与独立练习

建立工具任务 EVAL：schema 合法率、选工具准确率、参数准确率、执行成功率、任务成功率与成本。

记录实验配置、实际结果、失败和限制；不要仅凭代码可运行判断算法正确性。真实 trainer 的本地验证见 [运行指南](../local-validation.md)。
