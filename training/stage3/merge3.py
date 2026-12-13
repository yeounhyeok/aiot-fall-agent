"""Merge the verified native BF16 base and final LoRA, preserving the base tensor layout."""
import argparse, hashlib, json, shutil, struct
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import load_file
p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('adapter',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
src,=a.base.glob('*.safetensors'); adapter=a.adapter/'adapter_model.safetensors'
assert sha(src)=='aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1'
c=json.loads((a.adapter/'adapter_config.json').read_text()); assert (c['r'],c['lora_alpha'],c['bias'],c['use_dora'],c['use_rslora'])==(8,16,'none',False,False)
a.out.mkdir(exist_ok=True);dest=a.out/src.name
for f in a.base.iterdir():
    if f.suffix in ('.json','.txt','.jinja'):shutil.copyfile(f,a.out/f.name)
shutil.copyfile(src,dest); lora=load_file(str(adapter)); n=0
with safe_open(str(src),framework='pt') as base,dest.open('r+b') as f:
    length=struct.unpack('<Q',f.read(8))[0]; meta=json.loads(f.read(length)); start=f.tell()
    for k in sorted(lora):
        if not k.endswith('.lora_A.weight'):continue
        stem=k.removesuffix('.lora_A.weight'); key=stem.removeprefix('base_model.model.')+'.weight'; assert key.startswith('model.language_model.layers.')
        A=lora[k].float(); B=lora[stem+'.lora_B.weight'].float(); assert A.shape[0]==B.shape[1]==8
        w=base.get_tensor(key); assert w.dtype==torch.bfloat16
        merged=(w.float()+2.0*(B@A)).to(w.dtype); assert torch.isfinite(merged).all() and not torch.equal(merged,w)
        lo,hi=meta[key]['data_offsets']; data=merged.contiguous().view(torch.uint8).numpy().tobytes(); assert len(data)==hi-lo
        f.seek(start+lo);f.write(data);n+=1
assert n>0 and 2*n==len(lora)
print(json.dumps({'changed_text_matrices':n,'consumed_adapter_tensors':len(lora),'rank':8,'alpha':16,'base_dtype':'bf16','delta_product':'fp32','merged_dtype':'bf16','merged_shard_sha256':sha(dest)}))
