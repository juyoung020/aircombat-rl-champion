"""스위스 상위 300 (top300/all_final.csv 순위) 을 정책 가중치 코사인으로 무리 짓기 (12-03 사용자 "탑 300 코사인 유사도 98 % 로 무리 갈라 봐").

    python cluster_top300.py [문턱 0.98]

- 가중치 = 정책망만 (몸통 policy_net · 행동 머리 action_net, 정규화 버퍼 · 가치망 빼고), 모델마다 한 줄로 펴서 단위 길이로.
- 층 모양 (스위스 목록의 sig 와 같은 뜻) 이 다른 모델끼리는 비교하지 않는다 -- 다른 구조는 늘 다른 무리.
- 순위가 높은 모델부터 대표로 세우고, 아직 무리 없는 모델 중 대표와 코사인 >= 문턱인 것을 그 무리에 넣는다 (12-01 · 12-02 와 같은 방식).
결과: cluster_top300_<문턱>.json (무리마다 대표 · 순위 · 구성원) 과 화면 표.
"""
import csv
import io
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import torch

W = Path("C:/aircombat-ab/hunt/swiss_1202")
TH = float(sys.argv[1]) if len(sys.argv) > 1 else 0.98


def policy_vec(src: str):
    with zipfile.ZipFile(src) as f:
        sd = torch.load(io.BytesIO(f.read("policy.pth")), map_location="cpu", weights_only=False)
    ks = sorted(k for k in sd if hasattr(sd[k], "dtype") and sd[k].dtype.is_floating_point
                and ("policy_net" in k or k.startswith("action_net")))
    sig = tuple((k, tuple(sd[k].shape)) for k in ks)
    return sig, torch.cat([sd[k].float().flatten() for k in ks])


def main():
    rows = list(csv.reader(open(W / "top300" / "all_final.csv", encoding="utf-8-sig")))
    head, rows = rows[0], rows[1:]
    rows = [(int(r[0]), r[1], r[-1]) for r in rows]                 # (순위, 이름, zip)
    by_sig = defaultdict(list)
    bad = []
    for rank, name, src in rows:
        try:
            sig, v = policy_vec(src)
        except Exception as e:  # noqa: BLE001
            bad.append((name, repr(e)[:80]))
            continue
        by_sig[sig].append((rank, name, src, v / v.norm()))
    groups = []
    for sig, ms in by_sig.items():
        ms.sort(key=lambda m: m[0])
        X = torch.stack([m[3] for m in ms])
        C = X @ X.T
        used = set()
        for i in range(len(ms)):
            if i in used:
                continue
            g = [j for j in range(len(ms)) if j not in used and float(C[i, j]) >= TH]
            used.update(g)
            groups.append(dict(rep=ms[i][1], rep_rank=ms[i][0], rep_src=ms[i][2], size=len(g),
                               members=[dict(name=ms[j][1], rank=ms[j][0], cos=round(float(C[i, j]), 4)) for j in g],
                               body=[s for k, s in sig if "policy_net" in k and len(s) == 2]))
    groups.sort(key=lambda g: g["rep_rank"])
    out = W / f"cluster_top300_{TH}.json"
    out.write_text(json.dumps(dict(threshold=TH, n_models=len(rows) - len(bad), unreadable=bad, groups=groups),
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"상위 {len(rows)} 개 (못 읽음 {len(bad)}) · 구조 {len(by_sig)} 종 -> 코사인 {TH} 무리 {len(groups)} 개   ({out.name})")
    for g in groups:
        shape = "x".join(str(s[0]) for s in g["body"])
        tail = f"  ..  {g['members'][-1]['name']} ({g['members'][-1]['rank']}위)" if g["size"] > 1 else ""
        print(f"  대표 {g['rep_rank']:3d}위 {g['rep']:<52s} 몸통 {shape:<10s} 구성원 {g['size']:3d}{tail}")
    for n, e in bad:
        print(f"  못 읽음 {n}: {e}")


if __name__ == "__main__":
    main()
