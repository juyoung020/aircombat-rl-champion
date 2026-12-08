# 기준 이터 전후 검증 비교: python eval_cmp.py <eval.txt> <기준이터> [전 구간 길이]
import re,sys,statistics as st
f,cut=sys.argv[1],int(sys.argv[2]); span=int(sys.argv[3]) if len(sys.argv)>3 else 4000
T6=["teamA_aggro","teamA_turtle","teamB_hitrun","teamB_turnfight","teamC_energy","teamC_headon"]
res={};cur=None
for L in open(f,encoding="utf-8"):
    m=re.search(r"이터 (\d+)\)",L)
    if L.startswith("###") and m: cur=int(m.group(1));res[cur]={"opp":{}}
    if cur is None: continue
    m=re.search(r"평균 ([\d.]+)%",L)
    if "최악" in L and m: res[cur]["avg"]=float(m.group(1))
    p=L.split()
    if len(p)>=5 and p[1].endswith("%") and p[2].endswith("%"):
        res[cur]["opp"][p[0]]=(float(p[2][:-1]),float(p[3][:-1]),float(p[4][:-1]))
def grp(sel):
    r=[v for k,v in res.items() if sel(k) and "avg" in v]
    if not r: return None
    six=[st.mean(v["opp"][t][0] for t in T6) for v in r if all(t in v["opp"] for t in T6)]
    o={}
    for name in ["past_x512_it66010","teamC_energy","teamA_turtle","특별_bt3"]:
        x=[v["opp"][name] for v in r if name in v["opp"]]
        if x: o[name]=tuple(round(st.mean(a[i] for a in x)) for i in range(3))
    return len(r),st.mean(v["avg"] for v in r),st.mean(six) if six else float("nan"),o
for lab,sel in [("전",lambda k:cut-span<=k<cut),("후",lambda k:k>=cut)]:
    g=grp(sel)
    if g: print(f"{lab} n={g[0]}  평균 결판승률 {g[1]:.1f}  6팀 승률 {g[2]:.1f}  "+"  ".join(f"{k}:{v[0]}/{v[1]}/{v[2]}" for k,v in g[3].items()))
