"""Test 8A: bounded shared-code pilot; not a production data gate."""
import os,sys,time,json,subprocess,gc
from pathlib import Path
START=time.monotonic()
ROOT=Path("/kaggle/working")
CODE=ROOT/"pixel2-code"
DATA=ROOT/"pilot-data"
OUT=ROOT/"readiness-output"
DATA.mkdir(parents=True,exist_ok=True)
PIN="1f6852c89f2bd7289373265587012eec815edd37"
def log(stage,**fields):
    print(json.dumps({"stage":stage,"elapsed_s":round(time.monotonic()-START,3),**fields}),flush=True)
def remaining():
    return max(1,int(280-(time.monotonic()-START)))
subprocess.run(["git","init",str(CODE)],check=True,timeout=remaining())
subprocess.run(["git","-C",str(CODE),"fetch","--depth=1","https://github.com/bala2006/pixel.git",PIN],check=True,timeout=remaining())
subprocess.run(["git","-C",str(CODE),"checkout","--detach","FETCH_HEAD"],check=True,timeout=remaining())
assert subprocess.check_output(["git","-C",str(CODE),"rev-parse","HEAD"],text=True).strip()==PIN
sys.path.insert(0,str(CODE/"src"))
os.environ["PYTHONPATH"]=str(CODE/"src")+os.pathsep+os.environ.get("PYTHONPATH","")
import torch
from pixel2.model import Pixel2
from pixel2.data import digest
from transformers import AutoTokenizer,AutoModelForCausalLM
assert torch.cuda.device_count()==2 and all("T4" in torch.cuda.get_device_name(i) for i in range(2))
torch.manual_seed(42)
names=["LiquidAI/LFM2.5-350M","LiquidAI/LFM2.5-230M"]
tok=AutoTokenizer.from_pretrained(names[0])
tok2=AutoTokenizer.from_pretrained(names[1])
assert tok.get_vocab()==tok2.get_vocab()
train=[
"Android intents describe an action and may identify the destination component explicitly.",
"A tool call must use a supported function and arguments that match the function schema.",
"An assistant verifies the result of each action before reporting that a task succeeded.",
"To find a file, inspect its directory, filename, extension, size and modified date.",
"A binary search divides an ordered list into smaller intervals until the target is found.",
"Structured concurrency propagates cancellation to child tasks and manages their lifetime.",
"An effective explanation distinguishes a measured fact from a proposed hypothesis.",
"Calendar events require the appropriate timezone, date, duration and participant information.",
"Experts in a sparse neural network process selected tokens according to routing scores.",
"When a permission is missing, explain the limitation rather than bypassing the permission.",
"The area of a rectangle is the product of its length and width.",
"Training validation uses examples that were not included in the training objective."
]
dev=[
"To reduce energy usage, measure real device latency and power rather than theoretical peak throughput.",
"An accessibility observation can contain labels and bounds but should not be mistaken for action success.",
"An algorithm that sorts records should define how equal keys are ordered.",
"A checkpoint must include optimizer state and the data cursor for reliable training continuation."
]
def blocks(texts,n):
    # Authored pilot sequences only; deterministic repeats, not claimed unique production data.
    ids=tok.encode(("\n".join(texts)+"\n")*80,add_special_tokens=False)
    assert len(ids)>=n*128+1
    return torch.tensor(ids[:n*128],dtype=torch.long).reshape(n,128),torch.tensor(ids[1:n*128+1],dtype=torch.long).reshape(n,128)
x,y=blocks(train,16)
dx,dy=blocks(dev,4)
allx=torch.cat([x,dx])
mix=None;revisions=[]
for name,w in zip(names,[.8,.2]):
    model=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float16).eval().to("cuda:0")
    revisions.append({"name":name,"revision":getattr(model.config,"_commit_hash",None) or "unresolved-pilot"})
    chunks=[]
    with torch.inference_mode():
        for inp in allx.split(2):
            z=model(input_ids=inp.to("cuda:0"),use_cache=False).logits.float()
            assert torch.isfinite(z).all()
            chunks.append((z/2.).softmax(-1).cpu())
    probs=torch.cat(chunks)
    mix=probs.mul_(w) if mix is None else mix.add_(probs,alpha=w)
    del model,chunks,probs,z
    gc.collect();torch.cuda.empty_cache()
    log("teacher_prepared",teacher=name)
v,idx=mix.topk(32,dim=-1);tail=(1-v.sum(-1)).clamp_min(0);del mix
def shard(name,xx,yy,lo,hi,repeats):
    p=DATA/name
    c={"x":xx.repeat((repeats,1)),"y":yy.repeat((repeats,1)),"p":v[lo:hi].repeat((repeats,1,1)),"i":idx[lo:hi].repeat((repeats,1,1)),"tail":tail[lo:hi].repeat((repeats,1)),"vocab":65536}
    torch.save(c,p)
    return {"path":name,"sha256":digest(p),"rows":len(c["x"])}
train_item=shard("train.pt",x,y,0,16,12)
dev_item=shard("dev.pt",dx,dy,16,20,1)
torch.manual_seed(42)
initial=DATA/"init.pt"
student=Pixel2()
torch.save({"model":student.state_dict()},initial)
del student;gc.collect()
manifest={"sequence_length":128,"vocab":65536,"temperature":2,"tokenizer_revision":tok.init_kwargs.get("_commit_hash") or "unresolved-pilot","teacher_revisions":revisions,"dataset_provenance":"Small authored repeated pilot sequences; separate dev text; NOT production corpus","synthetic":True,"initial_weights_sha256":digest(initial),"initialization_provenance":"Seeded random prototype only; no transferred weights","train":[train_item],"dev":[dev_item]}
mp=DATA/"manifest.json";mp.write_text(json.dumps(manifest,indent=2))
log("pilot_ready",source_commit=PIN,train_rows=train_item["rows"],distinct_base_rows=16,dev_rows=4,production_data_gate=False)
budget=remaining()
assert budget>=70,"Too little time for fresh-process smoke"
cmd=[sys.executable,str(CODE/"scripts/pixel2_readiness.py"),"--config",str(CODE/"configs/pixel2/prototype.json"),"--manifest",str(mp),"--initial-weights",str(initial),"--output",str(OUT),"--budget",str(budget-5),"--allow-pilot"]
subprocess.run(cmd,check=True,timeout=remaining())
result=json.loads((OUT/"readiness.json").read_text())
assert result["status"]=="passed" and result["production_data_gate"] is False
log("test8_pilot_complete",status="passed",source_commit=PIN,production_data_gate=False,report=result)
