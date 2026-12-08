"""착취자 사본(league/*.pt, actor 만) -> 평가용 SB3 zip (본체 last.zip 에 actor 가중치를 덮는다).

    python export_expsnap.py <실행 폴더 v2obs> <출력 폴더> 이름=프로필:이터시작:이터끝 ...
스타일 구간마다 Elo 최고 사본 하나를 꺼낸다.
"""
import json, sys, re
from pathlib import Path
sys.path.insert(0, r"C:\aircombat-rl-private\student")
import torch
import my_network as N

run, out = Path(sys.argv[1]), Path(sys.argv[2])
d = json.load(open(run / "league.json", encoding="utf-8"))
snaps = [m for m in d["members"] if m.get("kind") == "exp_snap"]
base = N.load(str(run / "last.zip"), device="cpu")
for spec in sys.argv[3:]:
    name, rest = spec.split("=", 1)
    prof, lo, hi = rest.split(":")
    c = [m for m in snaps if m.get("profile") == prof and int(lo) <= int(re.search(r"@(\d+)", m["tag"]).group(1)) < int(hi)]
    if not c:
        print(name, "후보 없음"); continue
    b = max(c, key=lambda m: m["elo"])
    sd = torch.load(str(run / b["path"]), map_location="cpu")
    miss, unexp = base.policy.load_state_dict(sd, strict=False)
    assert not unexp, unexp
    itn = b["tag"].rsplit("@", 1)[1]
    f = out / f"exp_{name}_it{itn}.zip"
    base.save(str(f))
    print(name, b["tag"], f"Elo {b['elo']:.0f}", "후보", len(c), "->", f.name)
    base = N.load(str(run / "last.zip"), device="cpu")
