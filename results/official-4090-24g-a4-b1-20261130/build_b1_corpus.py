import gzip,json,os,hashlib
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
M="/root/sj-tmp/models/Meta-Llama-3-8B";O="/root/sj-tmp/smoke-run/b1-corpus";os.makedirs(O,exist_ok=True)
tok=AutoTokenizer.from_pretrained(M);L=1023;MIN=64;NEED=72000
def usable(t):
    ids=tok(t,add_special_tokens=False).input_ids;u=0
    for s in range(0,len(ids),L):
        c=ids[s:s+L]
        if len(c)>=MIN:u+=len(c)
    return u
def take(it,path,seen):
    n=u=0
    with open(path,"w",encoding="utf-8") as f:
        for t in it:
            t=t.strip();h=hashlib.sha256(t.encode()).hexdigest()
            if not t or h in seen:continue
            k=usable(t)
            if k==0:continue
            seen.add(h);f.write(json.dumps({"text":t},ensure_ascii=False)+"\n");n+=1;u+=k
            if u>=NEED:break
    print(path,"docs",n,"usable_excl",u,flush=True);return u
def c4():
    p=hf_hub_download("allenai/c4","en/c4-train.00000-of-01024.json.gz",repo_type="dataset")
    with gzip.open(p,"rt",encoding="utf-8") as f:
        for line in f:yield json.loads(line)["text"]
def wiki():
    from datasets import load_dataset
    ds=load_dataset("Salesforce/wikitext","wikitext-2-raw-v1",split="train");cur=[]
    for r in ds:
        x=r["text"]
        if x.startswith(" = ") and not x.startswith(" = = ") and cur:
            yield "".join(cur);cur=[]
        cur.append(x)
    if cur:yield "".join(cur)
seen=set()
a=take(c4(),O+"/cal.jsonl",seen);b=take(wiki(),O+"/eval.jsonl",seen)
print("BUILD_OK" if a>=NEED and b>=NEED else "BUILD_SHORT")
