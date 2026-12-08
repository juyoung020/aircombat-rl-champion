"""서두 궤적으로 상대를 알아볼 수 있나: 특징 뽑기 + 최근접 이웃 (한 판 빼고 맞히기).
    python ident.py <opening.pkl> [시각 t_id]"""
import math
import pickle
import sys

import numpy as np

from fast2 import COLS

C = {n: i for i, n in enumerate(COLS)}


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def features(tr, t_id):
    """상대(o) 의 서두: 기수 변화 · 속도 변화 · 뱅크를 '나를 향한 쪽' 부호로 정규화해 2 초 간격으로."""
    t = tr[:, C["t"]]
    dx, dy = tr[0, C["bx"]] - tr[0, C["ox"]], tr[0, C["by"]] - tr[0, C["oy"]]
    s0 = 1.0 if wrap(math.atan2(dx, dy) - tr[0, C["opsi"]]) >= 0 else -1.0      # 상대 기수 기준 내가 오른쪽이면 +
    f = []
    ts = np.arange(1.0, t_id + 1e-6, 1.0)
    for tt in ts:
        i = min(len(tr) - 1, int(round(tt * 20)) - 1)
        f += [s0 * math.degrees(wrap(tr[i, C["opsi"]] - tr[0, C["opsi"]])) / 30.0,
              (tr[i, C["ov"]] - tr[0, C["ov"]]) / 20.0,
              s0 * math.degrees(tr[i, C["ophi"]]) / 40.0,
              (tr[i, C["oh"]] - 20000.0) / 40.0]
    return np.array(f)


if __name__ == "__main__":
    data = pickle.load(open(sys.argv[1], "rb"))
    t_id = float(sys.argv[2]) if len(sys.argv) > 2 else 8.0
    names = list(data)
    X, y = [], []
    for k, o in enumerate(names):
        for tr in data[o]:
            if len(tr) >= t_id * 20 - 1:
                X.append(features(tr, t_id)); y.append(k)
    X, y = np.array(X), np.array(y)
    D = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
    np.fill_diagonal(D, 1e9)
    nn = D.argmin(axis=1)
    acc = (y[nn] == y).mean()
    print(f"t_id {t_id} s: 특징 {X.shape[1]} 칸, 표본 {len(y)}, 최근접 이웃 정확도 {acc:.1%}")
    conf = {}
    for a, b in zip(y, y[nn]):
        if a != b:
            conf[(names[a], names[b])] = conf.get((names[a], names[b]), 0) + 1
    for (a, b), n in sorted(conf.items(), key=lambda kv: -kv[1])[:25]:
        print(f"  {a} -> {b}: {n}")
    # 상대별 안 흩어짐 · 가장 가까운 다른 상대
    cen = np.array([X[y == k].mean(axis=0) for k in range(len(names))])
    for k, o in enumerate(names):
        spread = np.linalg.norm(X[y == k] - cen[k], axis=1).mean()
        d = np.linalg.norm(cen - cen[k], axis=1); d[k] = 1e9
        j = int(d.argmin())
        print(f"  {o:24s} 흩어짐 {spread:5.2f} | 가장 가까운 상대 {names[j]} 거리 {d[j]:5.2f}")
