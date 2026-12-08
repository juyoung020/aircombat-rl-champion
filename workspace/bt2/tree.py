"""작은 결정 트리 (지니, 축에 나란한 분할) -- 상대 부류 알아보기 규칙을 뽑는 데 쓴다.  sklearn 없이."""
import numpy as np


def _gini(y, k):
    if len(y) == 0:
        return 0.0
    p = np.bincount(y, minlength=k) / len(y)
    return 1.0 - float((p * p).sum())


def fit(X, y, k, max_depth=5, min_leaf=8, depth=0):
    counts = np.bincount(y, minlength=k)
    node = dict(leaf=True, cls=int(counts.argmax()), n=int(len(y)), counts=counts.tolist())
    if depth >= max_depth or len(y) < 2 * min_leaf or counts.max() == len(y):
        return node
    best = (1e-9, None, None)
    base = _gini(y, k)
    for f in range(X.shape[1]):
        vals = np.unique(X[:, f])
        if len(vals) < 2:
            continue
        cand = (vals[:-1] + vals[1:]) / 2.0
        if len(cand) > 40:
            cand = np.quantile(X[:, f], np.linspace(0.03, 0.97, 40))
        for th in cand:
            left = X[:, f] <= th
            nl = int(left.sum())
            if nl < min_leaf or len(y) - nl < min_leaf:
                continue
            gain = base - (nl * _gini(y[left], k) + (len(y) - nl) * _gini(y[~left], k)) / len(y)
            if gain > best[0]:
                best = (gain, f, float(th))
    if best[1] is None:
        return node
    _, f, th = best
    left = X[:, f] <= th
    return dict(leaf=False, f=f, th=th, n=int(len(y)),
                lo=fit(X[left], y[left], k, max_depth, min_leaf, depth + 1),
                hi=fit(X[~left], y[~left], k, max_depth, min_leaf, depth + 1))


def predict(node, x):
    while not node["leaf"]:
        node = node["lo"] if x[node["f"]] <= node["th"] else node["hi"]
    return node["cls"]


def to_code(node, names, labels, indent=1):
    """파이썬 if/else 줄들 (규칙으로 옮겨 적기 위한 것)."""
    pad = "    " * indent
    if node["leaf"]:
        c = node["counts"]
        return [f"{pad}return {labels[node['cls']]!r}    # {node['n']} 판: " + ", ".join(f"{labels[i]} {v}" for i, v in enumerate(c) if v)]
    out = [f"{pad}if f[{names[node['f']]!r}] <= {node['th']:.2f}:"]
    out += to_code(node["lo"], names, labels, indent + 1)
    out += to_code(node["hi"], names, labels, indent)
    return out
