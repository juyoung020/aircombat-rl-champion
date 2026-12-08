"""스위스 12-02: 개체 하나 x 상대 여럿 짝 대결을 하나씩 만들어 본다 (오류면 추적 끝 몇 줄).
    python compat.py <개체 id> <상대 id,...>      (환경 = 그 개체 격자 서버와 같게)"""
import sys
import traceback
sys.path.insert(0, "C:/aircombat-rl-private/student"); sys.path.insert(0, "C:/aircombat-rl-private/student/gpu")
import json
import torch
from gpu import val_kernel as VK

W = "C:/aircombat-ab/hunt/swiss_1202"
me = int(sys.argv[1]); opps = [int(x) for x in sys.argv[2].split(",")]
pt = lambda i: f"{W}/sd/{i}.pt"   # noqa: E731
for o in opps:
    try:
        g = VK.Gauntlet([pt(me)], [("o0", pt(o))], 6, "cuda", pair=True)
        r = g.run([pt(me)], 1)
        rec = getattr(g, "pair_rec", {}).get("0")
        print(f"OK {me} vs {o}: {g.start_codes} {json.dumps(rec)}", flush=True)
        del g
        torch.cuda.empty_cache()
    except Exception as e:  # noqa: BLE001
        tb = traceback.extract_tb(e.__traceback__)[-3:]
        print(f"ERR {me} vs {o}: {type(e).__name__}: {str(e)[:160]} @ " +
              " <- ".join(f"{f.filename.split(chr(92))[-1].split('/')[-1]}:{f.lineno}" for f in reversed(tb)), flush=True)
