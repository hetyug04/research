"""Run Qwen locally on the original/companion pairs, one forward pass per prompt.
Use the archived primer strings, but recompute BOTH sides here with FP32 on CPU.
"""
from pathlib import Path
from collections import Counter, defaultdict
import ast, csv, os, sys, time
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
t0=time.monotonic()
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(min(6, max(1, (os.cpu_count() or 4)//2)))
folder=Path(__file__).resolve().parent
archive=Path.home()/'.gemini/antigravity/scratch/token1-falsification'
config={}
for node in ast.parse((archive/'run_pilot.py').read_text(encoding='utf-8-sig')).body:
    if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id in {'PRIMERS','TRUE_VARIANTS','FALSE_VARIANTS','MODEL_PATH'}:
        config[node.targets[0].id]=ast.literal_eval(node.value)
path=sys.argv[1] if len(sys.argv)>1 else config['MODEL_PATH']
tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
labels=[]
for key in ('TRUE_VARIANTS','FALSE_VARIANTS'):
    enc=[tok.encode(s,add_special_tokens=False) for s in config[key]]
    assert all(len(x)==1 for x in enc)
    labels.append([x[0] for x in enc])
buckets=defaultdict(list)
with open(folder/'pairs.csv',encoding='utf-8') as f:
    for p in csv.DictReader(f):
        for order,primer in config['PRIMERS'].items():
            for col in ('original','companion'):
                ids=tok.encode(primer+'Statement: '+p[col]+'\nAnswer:',add_special_tokens=True)
                buckets[len(ids)].append((p['source_id'],order,col,p[col+'_truth'],ids))
print('Inputs',sum(map(len,buckets.values())),'torch',torch.__version__,'cpu-fp32',torch.get_num_threads(),'threads',flush=True)
model=AutoModelForCausalLM.from_pretrained(path,dtype=torch.float32,local_files_only=True,trust_remote_code=False,use_safetensors=True).eval()
print('Loaded',model.__class__.__name__,flush=True)
out=[]
with torch.inference_mode():
    for length,b in sorted(buckets.items()):
        for j in range(0,len(b),16):
            part=b[j:j+16]
            x=torch.tensor([p[-1] for p in part],dtype=torch.long)
            y=model(input_ids=x,use_cache=False,logits_to_keep=1).logits[:,-1,:].float()
            assert torch.isfinite(y).all()
            top=y.argmax(1).tolist()
            prob=(y[:,labels[0]].logsumexp(1)-y[:,labels[1]].logsumexp(1)).sigmoid().tolist()
            for (pid,order,col,truth,ids),idx,pt in zip(part,top,prob):
                out.append(dict(source_id=pid,order=order,version=col,truth=truth,top_token=tok.decode([idx]),p_true_given_binary=pt))
        print('Scored',len(out),round(time.monotonic()-t0,1),'s',flush=True)
assert len(out)==192
with open(folder/'scored.csv','w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
for order in config['PRIMERS']:
    by=defaultdict(dict)
    for row in out:
        if row['order']==order: by[row['source_id']][row['version']]=row
    print(order,'top tokens:',Counter(row['top_token'] for row in out if row['order']==order))
    print('Both top tokens correct:',sum(all(r['top_token'].strip().lower()==r['truth'].lower() for r in pair.values()) for pair in by.values()),'of',len(by))
    print('Companion has higher normalized True probability:',sum(pair['companion']['p_true_given_binary']>pair['original']['p_true_given_binary'] for pair in by.values()),'of',len(by))

