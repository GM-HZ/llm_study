"""生成可复现的小型 JSONL fixture，覆盖真实上游 Dataset schema。

仅由 run_stage.prepare 或手工调用 write_fixtures(data_dir) 使用。
不下载或引用第三方语料；所有记录为本项目自造测试句子。
"""
import json
from pathlib import Path

def message(role,content,tools=None,tool_calls=None):
    """SFT schema：显式保留可空字符串字段，工具对象序列化为 JSON 字符串。"""
    return {"role":role,"content":content,"reasoning_content":None,
            "tools":json.dumps(tools,ensure_ascii=False) if tools is not None else None,
            "tool_calls":json.dumps(tool_calls,ensure_ascii=False) if tool_calls is not None else None}

def write_jsonl(path,rows):
    """仅在新 workspace 创建文件，拒绝覆盖用户语料；每行一个 JSON 对象。"""
    with path.open("x",encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False)+"\n")

def write_fixtures(data_dir):
    """创建 pretrain/SFT/DPO/RLAIF/Agent 及独立 heldout JSONL。"""
    data_dir=Path(data_dir); data_dir.mkdir(parents=True,exist_ok=True)
    pairs=[("2+3等于几？","5","6"),("What is 1+1?","2","3"),
           ("天空常见的颜色？","蓝色","红色"),("Say hello.","Hello!","Goodbye."),
           ("3+4等于几？","7","9"),("What is 2+2?","4","5"),
           ("猫是什么动物？","哺乳动物","植物"),("Say thanks.","Thank you.","No.")]
    pre=[{"text":f"{q} {a}"} for q,a,_ in pairs]
    sft=[{"conversations":[message("user",q),message("assistant",a)]} for q,a,_ in pairs]
    dpo=[{"chosen":[message("user",q),message("assistant",a)],
          "rejected":[message("user",q),message("assistant",bad)]} for q,a,bad in pairs]
    tools=[{"type":"function","function":{"name":"calculate_math","description":"计算简单数学表达式",
             "parameters":{"type":"object","properties":{"expression":{"type":"string"}},"required":["expression"]}}}]
    agent=[{"conversations":[message("system","Use the provided tool.",tools),
                             message("user",f"Calculate {a}+{b} using the tool."),
                             message("assistant",str(a+b))],"gt":[str(a+b)]}
           for a,b in [(2,3),(1,1),(3,4),(4,5)]]
    for name,rows in {"pretrain.jsonl":pre,"sft.jsonl":sft,"dpo.jsonl":dpo,
                      "rlaif.jsonl":sft[:4],"agent.jsonl":agent,
                      "heldout.jsonl":[{"text":"A small independent validation sentence."}]}.items():
        write_jsonl(data_dir/name,rows)
