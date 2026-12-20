import json,glob,re,os
def cells(nbp):
    nb=json.load(open(nbp)); return [(i,''.join(c['source']),c['cell_type']) for i,c in enumerate(nb['cells'])]
def joinlines(s):
    return re.sub(r'\\\n\s*',' ',s)
def ext(d):
    mdp=glob.glob(d+'/kernel-metadata.json'); nbs=glob.glob(d+'/*.ipynb')
    if not mdp or not nbs: return None
    md=json.load(open(mdp[0])); nbp=nbs[0]; fn=os.path.relpath(nbp,'.')
    out=dict(id=md['id'],file=fn,gpu=md.get('enable_gpu'),shape=md.get('machine_shape'),ks=md.get('kernel_sources'),ds=md.get('dataset_sources'),env={},cmds=[],pips=[],thr={})
    for i,s,t in cells(nbp):
        if t!='code': continue
        for k,v in re.findall(r'os\.environ(?:\.setdefault)?\(?\[?\s*["\'](\w+)["\']\]?\s*(?:=|,)\s*["\']([^"\']*)["\']',s): out['env'].setdefault(k,(v,f'{fn}:cell{i}'))
        js=joinlines(s)
        for m in re.findall(r'^\s*!.*$',js,flags=re.M):
            m=m.strip()
            if 'pip install' in m: out['pips'].append((m[:130],f'{fn}:cell{i}'))
            elif 'python' in m or 'bash' in m: 
                out['cmds'].append((m,f'{fn}:cell{i}'))
                for k,v in re.findall(r'\b([A-Z_0-9]{3,})=([^\s\'"]+)',m): out['thr'].setdefault(k,(v,f'{fn}:cell{i}'))
    return out
