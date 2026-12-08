"""스위스 12-02: 참가 모델 전부 정책 가중치만 미리 뽑는다 (val_gpu._load_sd 그대로) -> sd/<번호>.pt + 목록 줄.
    python extract.py <작업 번호> <작업 수>"""
import sys, os, json, traceback
sys.path.insert(0, "C:/aircombat-rl-private/student"); sys.path.insert(0, "C:/aircombat-rl-private/student/gpu")
import numpy as np, torch
from gpu import val_gpu as VG
from gpu import league as LG
W = "C:/aircombat-ab/hunt/swiss_1202"
k, K = int(sys.argv[1]), int(sys.argv[2])
roster = json.load(open(f"{W}/roster_all.json", encoding="utf-8"))["roster"]
out = open(f"{W}/cat_{k}.jsonl", "w", encoding="utf-8")
for i, r in enumerate(roster):
    if i % K != k:
        continue
    src = r["path"]
    name = os.path.splitext(os.path.relpath(src, "C:/aircombat-ab"))[0].replace("\\", "/")
    try:
        sd, v = VG._load_sd(src)
        sd = {a: b.detach().cpu().contiguous() for a, b in sd.items()}
        cont = "log_std" in sd
        tab = None if cont else LG.StackedActor.head_table(sd)
        H = V = None
        if tab is not None:
            H = sorted({round(float(x), 4) for x in tab[:, 0]}); V = sorted({round(float(x), 4) for x in tab[:, 1]})
        fac = [int(x) for x in sd["act_factor"].tolist()] if "act_factor" in sd else None
        sig = repr(VG._sig(sd, v))
        torch.save({"sd": sd, "v": int(v)}, f"{W}/sd/{i}.pt")
        out.write(json.dumps(dict(id=i, name=name, src=src, v=int(v), sig=sig, cont=cont, H=H, V=V, factor=fac,
                                  nact=None if tab is None else int(len(tab)), copies=len(r["copies"])), ensure_ascii=False) + "\n")
    except Exception as e:  # noqa: BLE001
        out.write(json.dumps(dict(id=i, name=name, src=src, err=f"{type(e).__name__}: {e}"[:300]), ensure_ascii=False) + "\n")
    out.flush()
