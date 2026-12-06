"""MiniMind 真实训练脚本的前台运行器（本地、分阶段、可审计）。

prepare：复制选定源码至隔离 workspace 并生成合成 JSONL；
run：检查依赖产物→构造 CLI→显示命令→前台运行→保存日志/退出码。
不修改 study/upstream，不自动安装依赖、下载模型、调用云 API 或启动后台训练。
默认 CPU tiny profile；--mock-reward 只用于 RL wiring smoke。
"""
import argparse
import json
import os
import re
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from datetime import datetime,timezone
from tools.fixture_data import write_fixtures

ROOT=Path(__file__).resolve().parents[1]
STAGES=("tokenizer","pretrain","sft","lora","dpo","ppo","grpo","cispo","agent","distill","eval","export")
ALL=("tokenizer","pretrain","sft","lora","dpo","ppo","grpo","cispo","agent","distill","eval")
OUTPUT={"pretrain":"pretrain","sft":"full_sft","lora":"lora_tiny","dpo":"dpo",
        "ppo":"ppo_actor","grpo":"grpo","cispo":"cispo","agent":"agent","distill":"full_dist"}
PREVIOUS={"sft":["pretrain"],"lora":["full_sft"],"dpo":["full_sft"],"ppo":["full_sft"],
          "grpo":["full_sft"],"cispo":["full_sft"],"agent":["full_sft"],"distill":["full_sft","dpo"]}
RL={"ppo","grpo","cispo","agent"}

def current_commit():
    """读取本地 git HEAD 供实验溯源；非 Git 解压目录返回 None。"""
    try:
        return subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):
        return None

def prepare(root,source,profile):
    """建立新的隔离目录；已有 workspace 必须与 source/profile 匹配。

    只复制 Python/必要配置/许可证，不复制已下载语料或权重。
    fixture 用 exclusive create，避免覆盖现有数据。
    """
    manifest=root/"workspace.json"
    if root.exists():
        if not manifest.is_file():
            raise FileExistsError(f"refuse non-study workspace: {root}")
        actual=json.loads(manifest.read_text(encoding="utf-8"))
        if actual["source"]!=source or actual["profile"]!=profile:
            raise ValueError("workspace source/profile mismatch; use another workspace")
        return
    root.mkdir(parents=True)
    origin=ROOT/source
    for p in sorted(origin.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        dest=root/p.relative_to(origin)
        dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,dest)
    for name in ("model/tokenizer.json","model/tokenizer_config.json","requirements.txt","LICENSE"):
        dest=root/name; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(origin/name,dest)
    write_fixtures(root/"dataset")
    (root/"out").mkdir()
    (root/"logs").mkdir()
    manifest.write_text(json.dumps({"source":source,"profile":profile,"git_commit":current_commit(),
                                    "data":"synthetic fixtures, non-benchmark"},
                                   ensure_ascii=False,indent=2),encoding="utf-8")

def command(stage,root,profile,args):
    """返回 (argv,cwd,依赖权重前缀)；使用 argv 列表避免 shell 转义/注入。"""
    p=profile; h=str(p["hidden_size"]); layers=str(p["num_hidden_layers"])
    trainer=root/"trainer"; python=sys.executable
    if stage=="tokenizer":
        # 重新训练的词表仅独立实验，不能替换固定 model/tokenizer.json。
        code="import sys; from train_tokenizer import train_tokenizer; train_tokenizer(sys.argv[1],sys.argv[2],6400)"
        return [python,"-c",code,"../dataset/pretrain.jsonl","../model_learn_tokenizer"],trainer,[]
    if stage in ("eval","export"):
        cmd=[python,str(ROOT/"tools"/"inspect_checkpoint.py"),"--workspace",str(root),
             "--weight",args.weight,"--hidden-size",h,"--layers",layers,"--device",args.device]
        if stage=="export":
            cmd+=["--export-dir",str(root/"export"/args.weight)]
        return cmd,root,[args.weight]
    shared=["--device",args.device,"--dtype",args.dtype,"--epochs",str(p["epochs"]),
            "--batch_size",str(p["batch_size"]),"--num_workers","0","--accumulation_steps","1",
            "--log_interval","1","--save_interval","1","--max_seq_len",str(p["max_seq_len"]),
            "--from_resume",str(int(args.resume))]
    names={"pretrain":"train_pretrain.py","sft":"train_full_sft.py","lora":"train_lora.py",
           "dpo":"train_dpo.py","ppo":"train_ppo.py","grpo":"train_grpo.py",
           "cispo":"train_grpo.py","agent":"train_agent.py","distill":"train_distillation.py"}
    data={"pretrain":"pretrain","sft":"sft","lora":"sft","dpo":"dpo","ppo":"rlaif",
          "grpo":"rlaif","cispo":"rlaif","agent":"agent","distill":"sft"}
    shared+=["--data_path",f"../dataset/{data[stage]}.jsonl"]
    if stage=="distill":
        shared+=["--student_hidden_size",h,"--student_num_layers",layers,"--student_use_moe","0",
                 "--teacher_hidden_size",h,"--teacher_num_layers",layers,"--teacher_use_moe","0",
                 "--from_student_weight","full_sft","--from_teacher_weight","dpo","--save_weight","full_dist"]
    else:
        shared+=["--hidden_size",h,"--num_hidden_layers",layers,"--use_moe","0"]
        shared+=["--from_weight", "none" if stage=="pretrain" else "pretrain" if stage=="sft" else "full_sft"]
        if stage=="lora":
            shared+=["--lora_rank","4","--lora_name",OUTPUT[stage]]
        else:
            shared+=["--save_weight",OUTPUT[stage]]
    if stage=="pretrain":
        shared+=["--learning_rate",str(p["learning_rate"]),"--seed","42"]
    if stage in RL:
        shared+=["--max_gen_len",str(p["max_gen_len"]),"--rollout_engine","torch","--thinking_ratio","0"]
        if stage=="ppo":
            shared+=["--ppo_update_iters","1","--mini_batch_size",str(p["batch_size"])]
        else:
            shared+=["--num_generations",str(p["num_generations"]),
                     "--loss_type","grpo" if stage=="grpo" else "cispo"]
        if stage=="agent":
            shared+=["--max_total_len",str(p["max_total_len"])]
        if args.mock_reward:
            prefix=[python,str(ROOT/"tools"/"mock_reward_entry.py"),names[stage]]
            shared+=["--reward_model_path","TEST_ONLY_MOCK"]
        elif args.reward_model:
            prefix=[python,names[stage]]
            shared+=["--reward_model_path",str(Path(args.reward_model).resolve())]
        else:
            raise ValueError("RL requires --mock-reward (wiring only) or --reward-model PATH (trusted local model)")
    else:
        prefix=[python,names[stage]]
    return prefix+shared,trainer,PREVIOUS.get(stage,[])

def run(stage,root,profile,args):
    """运行一个阶段，校验依赖、拒绝默认覆盖、记录真实退出码与前台日志。"""
    cmd,cwd,required=command(stage,root,profile,args)
    print(f"[{stage}] cwd={cwd}\n{shlex.join(cmd)}",flush=True)
    if args.dry_run:
        return
    for prefix in required:
        p=root/"out"/f"{prefix}_{profile['hidden_size']}.pth"
        if not p.is_file():
            raise FileNotFoundError(f"missing prerequisite: {p}")
    if stage in OUTPUT:
        path=root/"out"/f"{OUTPUT[stage]}_{profile['hidden_size']}.pth"
        if path.exists() and not (args.overwrite or args.resume):
            raise FileExistsError(f"{path} exists; choose --resume, --overwrite or a new workspace")
    if stage=="tokenizer" and (root/"model_learn_tokenizer").exists() and not args.overwrite:
        raise FileExistsError("learned tokenizer exists; choose a new workspace or --overwrite")
    if stage in RL and args.reward_model and not args.mock_reward and not Path(args.reward_model).is_dir():
        raise FileNotFoundError("reward model directory must be local")
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    log=root/"logs"/f"{stage}-{stamp}.log"
    meta=root/"logs"/f"{stage}-{stamp}.json"
    record={"stage":stage,"argv":cmd,"cwd":str(cwd),"started_utc":stamp,
            "mock_reward":args.mock_reward if stage in RL else False,
            "status":"running"}
    meta.write_text(json.dumps(record,indent=2),encoding="utf-8")
    # 只使用前台子进程，流式打印同时保存日志；非0立即中止后续 stage。
    env=dict(os.environ,PYTHONUNBUFFERED="1",TOKENIZERS_PARALLELISM="false",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    if args.device=="cpu":
        env.setdefault("OMP_NUM_THREADS","1"); env.setdefault("MKL_NUM_THREADS","1")
    try:
        with log.open("w",encoding="utf-8") as f:
            proc=subprocess.Popen(cmd,cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace")
            try:
                for line in proc.stdout:
                    print(line,end="",flush=True); f.write(line); f.flush()
                code=proc.wait()
            except BaseException:
                proc.terminate(); proc.wait(); raise
        record.update(returncode=code,status="completed" if code==0 else "failed")
        if code:
            raise subprocess.CalledProcessError(code,cmd)
    except BaseException:
        record["status"]="failed"
        raise
    finally:
        record["finished_utc"]=datetime.now(timezone.utc).isoformat()
        meta.write_text(json.dumps(record,indent=2),encoding="utf-8")

def main():
    """入口：显式选择 prepare、单阶段或 all；默认不运行任何训练。"""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","all",*STAGES))
    parser.add_argument("--workspace",type=Path,default=ROOT/"runs"/"tiny")
    parser.add_argument("--source",choices=["study","upstream"],default="study")
    parser.add_argument("--profile",type=Path,default=ROOT/"configs"/"tiny.json")
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--dtype",choices=["bfloat16","float16"],default="bfloat16")
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--mock-reward",action="store_true")
    group.add_argument("--reward-model")
    parser.add_argument("--weight",default="full_sft")
    parser.add_argument("--dry-run",action="store_true")
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--resume",action="store_true")
    mode.add_argument("--overwrite",action="store_true")
    args=parser.parse_args()
    root=args.workspace.resolve()
    if root==ROOT or ROOT in root.parents and root.relative_to(ROOT).parts[0] in {"study","upstream","docs","examples","tests","tools","configs"}:
        parser.error("workspace must not overwrite repository source")
    if not re.fullmatch(r"[A-Za-z0-9_-]+",args.weight):
        parser.error("weight must be a simple checkpoint prefix")
    profile=json.loads(args.profile.read_text(encoding="utf-8"))
    for key in ("hidden_size","num_hidden_layers","max_seq_len","max_gen_len","max_total_len","batch_size","epochs","num_generations"):
        if type(profile.get(key)) is not int or profile[key]<=0:
            parser.error(f"profile {key} must be a positive integer")
    if profile["max_seq_len"]<2 or profile["max_total_len"]<2 or profile["num_generations"]<2:
        parser.error("sequence lengths and num_generations must be >=2")
    if profile["hidden_size"]%16 or profile["hidden_size"]<=0:
        parser.error("hidden_size must be a positive multiple of 16 (default 8 heads, even Dh)")
    if args.stage=="all" and not (args.mock_reward or args.reward_model):
        parser.error("all includes RL; specify --mock-reward or --reward-model")
    if not args.dry_run:
        prepare(root,args.source,profile)
    if args.stage=="prepare":
        print(f"workspace: {root} (dry_run={args.dry_run})")
        return
    for stage in ALL if args.stage=="all" else (args.stage,):
        run(stage,root,profile,args)

if __name__=="__main__":
    main()
