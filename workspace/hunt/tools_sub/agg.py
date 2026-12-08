import re,sys,collections
V6=['teamA_aggro','teamA_turtle','teamB_hitrun','teamB_turnfight','teamC_energy','teamC_headon']
txt=open(r'C:/aircombat-ab/hunt/x512/eval.txt',encoding='utf-8').read()
blocks=re.split(r'^### x512_it(\d+)',txt,flags=re.M)
res={}
for i in range(1,len(blocks),2):
    it=int(blocks[i]); b=blocks[i+1]
    d={}
    for m in re.finditer(r'^\s+(\S+)\s+\S+\s+(\S+)%\s+(\S+)%\s+(\S+)%',b,flags=re.M):
        d[m.group(1)]=tuple(float(x)/10 for x in m.group(2,3,4))  # 10 games
    res[it]=d
its=sorted(res)
step=int(sys.argv[1]) if len(sys.argv)>1 else 1000
lo=int(sys.argv[2]) if len(sys.argv)>2 else 0
buckets=collections.OrderedDict()
for it in its:
    if it<lo: continue
    k=(it//step)*step
    buckets.setdefault(k,[]).append(res[it])
print('bucket n | val6 W/L/D % | per-opp W:L (D)')
for k,lst in buckets.items():
    tot=[0,0,0]; per={o:[0,0,0] for o in V6}; n=0
    for d in lst:
        if not all(o in d for o in V6): continue
        n+=1
        for o in V6:
            for j in range(3): per[o][j]+=d[o][j]; tot[j]+=d[o][j]
    if n==0: continue
    g=sum(tot)
    s=' '.join(f"{o.split('_')[1][:4]} {per[o][0]:.0f}:{per[o][1]:.0f}({per[o][2]:.0f})" for o in V6)
    print(f"{k:6d} {n:2d} | {100*tot[0]/g:4.0f}/{100*tot[1]/g:3.0f}/{100*tot[2]/g:3.0f} | {s}")
