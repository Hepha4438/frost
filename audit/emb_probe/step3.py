import json,os,shutil,sys,subprocess
meta=json.load(open("meta_all.json")); files=json.load(open("files.json"))
tests=["02","03","04","05","06","07","01c2"]
def layout(src):
    if src.startswith("D:"): return "datasets/"+src[2:]
    return "notebooks/"+src
n=0
for k,v in meta.items():
    short=k.split("frost-release-")[1]
    root=f"/tmp/tree/k/{short}/input"
    shutil.rmtree(root,ignore_errors=True)
    for s in v["kernel_sources"]+["D:"+x for x in v["dataset_sources"]]:
        fl=files.get(s)
        if not fl: continue
        for f in fl:
            p=os.path.join(root,layout(s),f); os.makedirs(os.path.dirname(p),exist_ok=True); open(p,"w").close()
    n+=1
print(n,"trees")
