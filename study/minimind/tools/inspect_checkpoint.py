"""非交互式本地评测/导出：仅加载本项目 workspace 的可信 checkpoint。

输入固定结构配置与权重 prefix，输出 heldout CE、perplexity、greedy 样本；
可选导出 Hugging Face 格式。量化的独立数学实验见 chapter24。
"""
import argparse
import json
import math
from pathlib import Path
import sys
import torch

def inspect(workspace,weight,hidden,layers,device,export_dir=None):
    """权重→真实 MiniMind→固定独立文本 CE + greedy generation。

    该评测集只有一条自造句子，指标用于 wiring smoke，非通用能力 benchmark。
    """
    root=Path(workspace).resolve()
    sys.path.insert(0,str(root))
    from model.model_minimind import MiniMindConfig,MiniMindForCausalLM
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(root/"model"),local_files_only=True)
    config=MiniMindConfig(hidden_size=hidden,num_hidden_layers=layers,use_moe=False)
    model=MiniMindForCausalLM(config).to(device)
    state=torch.load(root/"out"/f"{weight}_{hidden}.pth",map_location=device,weights_only=True)
    model.load_state_dict(state,strict=True); model.eval()
    row=json.loads((root/"dataset"/"heldout.jsonl").read_text(encoding="utf-8").splitlines()[0])
    ids=tokenizer(row["text"],add_special_tokens=False,return_tensors="pt").input_ids.to(device)
    assert ids.shape[1]>=2
    with torch.inference_mode():
        loss=model(ids,labels=ids).loss.item()
        prompt=ids[:,:min(8,ids.size(1))]
        gen=model.generate(inputs=prompt,max_new_tokens=8,do_sample=False,eos_token_id=tokenizer.eos_token_id)
    report={"weight":weight,"loss":loss,"perplexity":math.exp(min(loss,80)),
            "effective_targets":ids.size(1)-1,"generated":tokenizer.decode(gen[0,prompt.size(1):].tolist())}
    if export_dir:
        dest=Path(export_dir)
        dest.mkdir(parents=True,exist_ok=False)
        # 保留配置和 tokenizer；自定义模型加载仍需 MiniMind 类定义。
        model.save_pretrained(dest,safe_serialization=False)
        tokenizer.save_pretrained(dest)
        report["export"]=str(dest)
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace",required=True)
    parser.add_argument("--weight",default="full_sft")
    parser.add_argument("--hidden-size",type=int,required=True)
    parser.add_argument("--layers",type=int,required=True)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--export-dir")
    args=parser.parse_args()
    print(json.dumps(inspect(args.workspace,args.weight,args.hidden_size,args.layers,args.device,args.export_dir),ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
