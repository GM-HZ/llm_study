"""真实 MiniMind 小配置 smoke test，非独立 TinyLM。

流程：加载固定源码→构造随机初始化 Dense/MoE→forward/CE→backward/AdamW
→因果性→prefill/decode cache 对齐→保存/恢复→greedy generate。
无需训练语料和预训练权重；需要 torch + transformers。GPU 由 --device 显式选择。
"""
import argparse
import copy
import json
from pathlib import Path
import sys
import tempfile
import torch

ROOT=Path(__file__).resolve().parents[1]

def check_model(device,source):
    """验证真实固定版本的 shape/数值/梯度/cache 不变量，返回实际测量值。

    B=2,T=6,D=32,Hq=4,Hkv=2,Dh=8,V=32,L=2。
    不使用原 tokenizer，直接构造合法合成 ID；测试 dtype 为 FP32。
    """
    sys.path.insert(0,str(ROOT/source))
    from model.model_minimind import MiniMindConfig,MiniMindForCausalLM

    torch.manual_seed(42)
    config=MiniMindConfig(hidden_size=32,num_hidden_layers=2,
        vocab_size=32,num_attention_heads=4,num_key_value_heads=2,
        head_dim=8,intermediate_size=64,max_position_embeddings=64,
        dropout=0.,flash_attn=False,use_moe=False)
    model=MiniMindForCausalLM(config).to(device)
    ids=torch.tensor([[1,4,5,6,7,2],[1,8,9,10,11,2]],device=device,dtype=torch.long)
    labels=ids.clone()
    labels[1,-1]=-100
    model.train()
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    before=model(ids,labels=labels)
    assert tuple(before.logits.shape)==(2,6,32)
    assert torch.isfinite(before.loss)
    # 使用同一组 logits 直接验证上游 CE 的 next-token shift。
    expected=torch.nn.functional.cross_entropy(
        before.logits[:,:-1].reshape(-1,32),labels[:,1:].reshape(-1),ignore_index=-100)
    torch.testing.assert_close(before.loss,expected)
    weight_before=model.model.embed_tokens.weight.detach().clone()
    opt.zero_grad(set_to_none=True)
    (before.loss+before.aux_loss).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    opt.step()
    assert not torch.equal(model.model.embed_tokens.weight,weight_before)
    model.eval()
    with torch.no_grad():
        full=model(ids,use_cache=True)
        first=model(ids[:,:-1],use_cache=True)
        cache=first.past_key_values
        # 每层 K/V 是 [B,S,Hkv,Dh]，S=5；不是重复后的 Hq 布局。
        assert len(cache)==2 and all(tuple(k.shape)==(2,5,2,8) and k.shape==v.shape for k,v in cache)
        last=model(ids[:,-1:],past_key_values=cache,use_cache=True)
        torch.testing.assert_close(last.logits,full.logits[:,-1:],atol=2e-5,rtol=2e-4)
        changed=ids.clone(); changed[:,-1]=12
        torch.testing.assert_close(model(changed).logits[:,:-1],full.logits[:,:-1],atol=2e-5,rtol=2e-4)
        # greedy 不涉及 top-k/top-p 随机性；eos=None 保证正好生成2步。
        generated=model.generate(inputs=ids,max_new_tokens=2,do_sample=False,eos_token_id=None,use_cache=True)
        assert generated.shape==(2,8)
        assert torch.equal(generated[:,:6],ids)
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/"model.pt"
        torch.save(model.state_dict(),path)
        restored=MiniMindForCausalLM(config).to(device).eval()
        restored.load_state_dict(torch.load(path,map_location=device,weights_only=True),strict=True)
        with torch.no_grad():
            torch.testing.assert_close(restored(ids).logits,full.logits)
    # 同样真实的 MoE forward/backward；验证 router 和专家图，不声称测试专家并行。
    moe_config=MiniMindConfig(hidden_size=32,num_hidden_layers=1,vocab_size=32,
        num_attention_heads=4,num_key_value_heads=2,head_dim=8,intermediate_size=64,
        moe_intermediate_size=64,num_experts=3,num_experts_per_tok=2,
        max_position_embeddings=64,dropout=0.,flash_attn=False,use_moe=True)
    moe=MiniMindForCausalLM(moe_config).to(device).train()
    out=moe(ids,labels=labels)
    assert torch.isfinite(out.loss) and torch.isfinite(out.aux_loss)
    (out.loss+out.aux_loss).backward()
    router=moe.model.layers[0].mlp.gate.weight.grad
    assert router is not None and torch.isfinite(router).all()
    return {"source":source,"torch":torch.__version__,"device":device,
            "dense_parameters":sum(p.numel() for p in model.parameters()),
            "dense_loss":before.loss.item(),"moe_aux_loss":out.aux_loss.item(),
            "checks":["forward","shifted CE","finite backward","optimizer update","causal mask",
                      "KV cache equivalence","greedy generation","state_dict roundtrip","MoE router gradient"]}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--source",choices=["study","upstream"],default="study")
    args=parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(check_model(args.device,args.source),ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
