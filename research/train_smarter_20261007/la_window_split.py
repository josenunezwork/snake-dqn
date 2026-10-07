import json, numpy as np, sys
sys.path.insert(0, '.'); import la_window_probe as probe
for arm in ("frp3","champion"):
    res=json.load(open(f"{arm}.json"))
    acc={}
    for r in res:
        d=json.load(open(r['file'].replace('/windows/','/deaths/').replace('.npz','.json')))
        grp='early' if d['fatal_frame']<5000 else 'late'
        a=acc.setdefault(grp,dict(n=0,closed_start=0,has_open=0,own_entry=0,later=0,blind=0,la_info=0,own_entry_capped_saw=0,pnr=[]))
        a['n']+=1
        R=r['rows']; snaps=probe.unpack(r['file'])
        op=[{k:(c>=row['L']) for k,c in enumerate(row['counts']) if c is not None} for row in R]
        ao=[any(o.values()) for o in op]
        if not ao[0]: a['closed_start']+=1
        if not any(ao): continue
        a['has_open']+=1
        ts=max(i for i,v in enumerate(ao) if v); a['pnr'].append(len(R)-1-ts)
        v2=snaps[ts]['v2_counts']; m=snaps[ts]['mask']
        legal_dirs=[d_ for d_ in range(3) if m[d_] or m[d_+3]]
        blind=all(int(v2[d_])>=160 for d_ in legal_dirs)
        vals=[c for c in R[ts]['counts'] if c is not None]
        if blind: a['blind']+=1
        if blind and max(vals)>=R[ts]['L'] and min(vals)<R[ts]['L']: a['la_info']+=1
        if op[ts].get(R[ts]['final'],False): a['later']+=1
        else:
            a['own_entry']+=1
            dt=R[ts]['final']%3; od={k%3 for k,v in op[ts].items() if v}
            if int(v2[dt])<max(int(v2[x]) for x in od): a['own_entry_capped_saw']+=1
    for g,a in acc.items():
        p=a.pop('pnr'); print(arm,g,a,'pnr median',np.median(p) if p else None)
