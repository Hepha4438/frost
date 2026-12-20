import sys,os,json
frost_dir=sys.argv[1]; sys.path.insert(0,frost_dir)
import frost.io as I
from frost import config as C
roots=[sys.argv[2]]
real=set()
for p in C.BENCHMARK_25_PAIRS:
    real.add((p.tissue,p.combo.split('/')[0])); real.add((p.tissue,p.target_assay))
for t in C.GATE_78_SPECS:
    real.add((t[1],t[2].split('/')[0])); real.add((t[1],t[3]))
res={}
for t,a in sorted(real):
    rep="scgpt"
    pats=[f"{t}/emb_{rep}/{a}_obs.csv",f"emb_{rep}/{t}_{a}_obs.csv",f"emb_{rep}/{a}_obs.csv"]
    pats2=[f"{t}/emb_{rep}/{a}_final.npy",f"emb_{rep}/{t}_{a}_final.npy",f"emb_{rep}/{t}_{a}.npy",f"{t}/{a}_{rep}.npy",f"emb_{rep}/{a}_final.npy"]
    acc=lambda p,t=t: I._emb_of_tissue(p,t)
    res[f"{t}|{a}|obs"]=I.find_path(pats,roots=roots,prefer_substring=t,accept=acc)
    res[f"{t}|{a}|npy"]=I.find_path(pats2,roots=roots,prefer_substring=t,accept=acc)
json.dump(res,open(sys.argv[3],"w"))
