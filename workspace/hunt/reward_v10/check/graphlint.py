"""플러그인 `terms` 가 CUDA 그래프 캡처를 깨는 호출을 안 하는지 CPU 에서 본다.

    python graphlint.py <플러그인.py> <reward.yaml>

GPU 는 본학습이 쓰는 중이라 캡처 자체는 못 돌린다 -- 대신 캡처를 깨는 호출을 막아 놓고 `terms` 를 돌린다.
    막는 것: 호스트 동기화 (`.item()` · `bool(텐서)` · `float(텐서)` · `.tolist()` · `.cpu()` · `.numpy()` · `nonzero`),
            파이썬 값으로 텐서 만들기 (`torch.tensor` · `torch.as_tensor` · `torch.from_numpy` -- 캡처 안에서는 H2D 복사가 된다),
            상태 재대입 (상태 텐서의 주소가 바뀌면 그래프가 옛 버퍼를 읽는다).
지금 학습에 쓰는 plugin_x.py 도 같은 검사를 통과한다 (검사 기준이 그래프에서 도는 플러그인과 맞는지 보는 대조).
엔진은 가벼운 선회율 모형 (`model="turn_rate"`), 판 3 초 -- 판 끝 · 리셋 경로를 여러 번 지난다.
"""
import os
import sys

plug = os.path.abspath(sys.argv[1])
os.environ["AIRCOMBAT_REWARD_PLUGIN"] = plug
os.environ["AIRCOMBAT_REWARD_FILE"] = os.path.abspath(sys.argv[2])
os.environ["CUDA_VISIBLE_DEVICES"] = ""
STUDENT = r"C:\aircombat-rl-private\student"
sys.path.insert(0, os.path.join(STUDENT, "gpu"))
sys.path.insert(0, STUDENT)
import torch  # noqa: E402

from gpu import combat as C  # noqa: E402
from gpu import reward_t as GR  # noqa: E402

B = 64
rw = GR.BatchReward(B, device="cpu")
eng = C.BatchEngine(B, device="cpu", model="turn_rate", t_max=3.0, spawn="arena", swap_p=0.5)
eng.reset(seed=1)
st = rw._pstate
ptr0 = st.data_ptr()
hits = []


def deny(name):
    def f(*a, **k):
        hits.append(name)
        raise RuntimeError(f"그래프에서 못 쓰는 호출: {name}")
    return f


orig_terms = GR.PLUGIN.terms
PATCH = {(torch.Tensor, n): deny(n) for n in ("item", "tolist", "cpu", "numpy", "nonzero", "__bool__", "__float__",
                                              "__int__", "__index__")}
PATCH.update({(torch, n): deny("torch." + n) for n in ("tensor", "as_tensor", "nonzero", "from_numpy")})


def guarded(ctx):
    saved = {k: getattr(*k) for k in PATCH}
    for (o, n), f in PATCH.items():
        setattr(o, n, f)
    try:
        return orig_terms(ctx)
    finally:
        for (o, n), f in saved.items():
            setattr(o, n, f)


GR.PLUGIN.terms = guarded
g = torch.Generator().manual_seed(0)
track_before = torch.zeros(B, 2)
n_end = 0
for k in range(200):
    a = torch.randint(0, C.ACTION_N, (B, 2), generator=g)
    track_before.copy_(eng.track)
    S, info = eng.step(None, a)
    total, t = rw.step(info["S_final"], info["health"], track_before, info["outcome"], eng=info["eng"])
    assert torch.isfinite(total).all()
    n_end += int(info["done"].sum())
    rw.prime(S, eng.health, eng.track, mask=info["done"])
assert st is rw._pstate and st.data_ptr() == ptr0, "상태 텐서가 재대입됐다"
print(os.path.basename(plug), ": 200 스텝 x", B, "환경, 끝난 판", n_end, ", 막은 호출", hits or "없음", ", 상태 주소 그대로 -- 통과")
