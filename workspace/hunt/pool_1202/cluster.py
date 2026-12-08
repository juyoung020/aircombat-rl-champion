"""새 대회 규칙 (이터 24,900~) 뒤에 쌓인 리그 구성원 -- 자가대전 스냅샷 · 착취자 사본 -- 을 정책 가중치 코사인 0.98 로 묶는다 (12-01 사용자 원칙)."""
import re, json, sys
from pathlib import Path
import torch
D = Path("C:/aircombat-ab/hunt/s68/s68/league")
IT0 = int(sys.argv[1]) if len(sys.argv) > 1 else 24900
TH = float(sys.argv[2]) if len(sys.argv) > 2 else 0.98
rows = []
for f in sorted(D.glob("*.pt")):
    m = re.match(r"\d+_(self@(\d+)|expsnap_(\w+)@(\d+))\.pt$", f.name)
    if not m:
        continue
    it = int(m.group(2) or m.group(4))
    if it < IT0:
        continue
    rows.append((m.group(1), it, f))
vecs, tags = [], []
for tag, it, f in rows:
    sd = torch.load(f, map_location="cpu", weights_only=False)
    sd = sd.get("sd", sd) if isinstance(sd, dict) else sd
    ks = [k for k in sd if hasattr(sd[k], "shape") and ("policy_net" in k or "action_net" in k) and sd[k].dtype.is_floating_point]
    if not ks:
        ks = [k for k in sd if hasattr(sd[k], "shape") and sd[k].dtype.is_floating_point and "value" not in k]
    v = torch.cat([sd[k].float().flatten() for k in sorted(ks)])
    vecs.append(v); tags.append(tag)
L = max(len(v) for v in vecs)
X = torch.stack([torch.nn.functional.pad(v, (0, L - len(v))) for v in vecs])
X = X / X.norm(dim=1, keepdim=True)
C = X @ X.T
left = list(range(len(tags)))
groups = []
order = sorted(left, key=lambda i: -int(re.search(r"\d+$", tags[i]).group()))   # 최신부터 대표
used = set()
for i in order:
    if i in used:
        continue
    g = [j for j in order if j not in used and C[i, j] >= TH]
    used.update(g)
    groups.append([tags[j] for j in g])
print(f"후보 {len(tags)} (자가대전 {sum(t.startswith('self') for t in tags)} · 착취자 사본 {sum(t.startswith('expsnap') for t in tags)}) -> 코사인 {TH} 무리 {len(groups)}")
for g in groups:
    print(f"  {len(g):3d}  {g[0]}  ..  {g[-1]}" if len(g) > 1 else f"  {len(g):3d}  {g[0]}")
json.dump(groups, open(f"C:/aircombat-ab/hunt/pool_1202/groups_{IT0}_{TH}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
