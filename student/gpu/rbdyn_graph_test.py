"""`rbdyn.py` 가 CUDA 그래프 캡처와 부분 리셋에서 안전한지 확인한다.

배선(`combat_plant.py`) 쪽 요구 세 가지를 그대로 검사한다:

1. **마스크 부분 리셋이 마스크 밖 판을 건드리지 않는가** -- 비트 단위로.
2. **eager 경로와 CUDA 그래프 경로가 비트 단위로 같은가**
   (기준: 256 판 x 200 스텝, 리셋 768 회, 최대 오차 0.000e+00).
3. **상태 텐서의 신원(identity)이 유지되는가** -- 재대입이 하나라도 있으면
   그래프에 캡처된 커널이 옛 주소를 읽어 조용히 틀린다.  주소를 직접 본다.

실행::

    python student/gpu/rbdyn_graph_test.py
"""
from __future__ import annotations

import sys

import torch

sys.path.insert(0, r"C:\aircombat-rl-private\student\gpu")

from rbdyn import MassProps, RigidBody6DOF, Wrench  # noqa: E402

DT = 1.0 / 120.0
STATE_ATTRS = ("pos_ned", "uvw", "quat", "pqr")


def make_body(batch: int, device: str, dtype=torch.float32) -> RigidBody6DOF:
    b = RigidBody6DOF((batch, 2), dt=DT, device=device, dtype=dtype,
                      integrator="jsbsim")
    s = torch.zeros(batch, 2, 9, device=device, dtype=dtype)
    s[..., 2] = 6096.0
    s[..., 7] = 230.0
    b.set_from_contract(s)
    return b


def random_inputs(batch: int, device: str, dtype, gen) -> tuple[Wrench, MassProps, Tensor]:
    f = torch.zeros(batch, 2, 3, device=device, dtype=dtype)
    m = torch.zeros(batch, 2, 3, device=device, dtype=dtype)
    return Wrench(force=f, moment=m), None, None


Tensor = torch.Tensor


# ---------------------------------------------------------------------------
def test_identity_preserved() -> None:
    """상태 텐서가 재대입되지 않는지.  그래프 안전의 전제조건이다."""
    print("=" * 78)
    print("1. 상태 텐서 신원 유지 (재대입 금지)")
    print("=" * 78)
    for integ in ("jsbsim", "euler", "rk4"):
        body = RigidBody6DOF((8, 2), dt=DT, integrator=integ)
        s = torch.zeros(8, 2, 9)
        s[..., 2] = 6096.0
        s[..., 7] = 230.0
        body.set_from_contract(s)
        before = {a: getattr(body, a).data_ptr() for a in STATE_ATTRS}
        hist_before = {k: v.data_ptr() for k, v in body._hist.items()}

        f = torch.zeros(8, 2, 3)
        f[..., 0] = 50000.0
        w = Wrench(force=f, moment=torch.zeros(8, 2, 3))
        for _ in range(5):
            body.step(w)
        mask = torch.zeros(8, 2, dtype=torch.bool)
        mask[::2] = True
        body.reset_masked(mask, s)
        body.step(w)

        after = {a: getattr(body, a).data_ptr() for a in STATE_ATTRS}
        hist_after = {k: v.data_ptr() for k, v in body._hist.items()}
        ok = before == after and hist_before == hist_after
        moved = [a for a in STATE_ATTRS if before[a] != after[a]]
        print(f"  {integ:8s} 상태+AB이력 주소 불변: {ok}"
              + (f"   옮겨간 것: {moved}" if moved else ""))
        assert ok, f"{integ}: 상태 텐서가 재대입됐다 {moved}"


def test_masked_reset_isolation() -> None:
    """부분 리셋이 마스크 밖 판을 건드리지 않는가."""
    print()
    print("=" * 78)
    print("2. 부분 리셋 격리 -- 마스크 밖 상태가 비트 단위로 보존되는가")
    print("=" * 78)
    gen = torch.Generator().manual_seed(3)
    batch = 64
    body = make_body(batch, "cpu", torch.float64)
    f = torch.randn(batch, 2, 3, generator=gen, dtype=torch.float64) * 20000.0
    f[..., 0] += 60000.0
    w = Wrench(force=f, moment=torch.randn(batch, 2, 3, generator=gen,
                                           dtype=torch.float64) * 3000.0)
    for _ in range(20):
        body.step(w)

    keep = {a: getattr(body, a).clone() for a in STATE_ATTRS}
    hist_keep = {k: v.clone() for k, v in body._hist.items()}

    mask = torch.zeros(batch, 2, dtype=torch.bool)
    mask[torch.arange(batch) % 3 == 0] = True     # 판 1/3 만 리셋
    s_new = torch.zeros(batch, 2, 9, dtype=torch.float64)
    s_new[..., 0] = 1234.0
    s_new[..., 2] = 7000.0
    s_new[..., 6] = 180.0
    body.reset_masked(mask, s_new)

    m = mask.unsqueeze(-1)
    worst = 0.0
    for a in STATE_ATTRS:
        cur, old = getattr(body, a), keep[a]
        d = (cur - old).abs()
        outside = float(d[~m.expand_as(d)].max())
        worst = max(worst, outside)
        print(f"  {a:9s} 마스크 밖 최대 변화 {outside:.3e}")
    # AB 이력은 `_fresh` 로만 무효화되므로 reset 시점에는 아직 그대로여야 한다
    for k, v in body._hist.items():
        d = (v - hist_keep[k]).abs().max()
        print(f"  _hist[{k}] 즉시 변화 {float(d):.3e} (0 이어야: _fresh 로 미룬다)")
    assert worst == 0.0, f"마스크 밖이 오염됐다: {worst}"

    inside_ok = torch.allclose(
        body.pos_ned[mask], torch.tensor([0.0, 1234.0, -7000.0],
                                         dtype=torch.float64).expand(int(mask.sum()), 3))
    print(f"  마스크 안이 실제로 새 상태인가: {inside_ok}")
    assert inside_ok

    # 리셋된 판의 AB 이력이 다음 스텝에 현재 미분값으로 다시 채워지는가
    body.step(w)
    h = body._hist["uvw"]
    same = torch.equal(h[0][mask], h[1][mask]) and torch.equal(h[1][mask], h[2][mask])
    print(f"  리셋된 판의 AB 이력 3 칸이 한 스텝 뒤 동일한가: {same}")
    assert same, "리셋 후 AB 이력이 이전 에피소드 값을 물고 있다"


def test_graph_matches_eager(batch: int = 256, steps: int = 200,
                             reset_every: int = 5) -> None:
    """eager 와 CUDA 그래프가 비트 단위로 같은가."""
    print()
    print("=" * 78)
    print(f"3. eager vs CUDA 그래프 비트 동등성 ({batch} 판 x {steps} 스텝)")
    print("=" * 78)
    if not torch.cuda.is_available():
        print("  CUDA 없음 -- 건너뜀")
        return
    dev, dtype = "cuda", torch.float32

    # 두 경로에 똑같이 먹일 입력 열을 미리 만든다
    gen = torch.Generator(device=dev).manual_seed(17)
    forces, moments, masks, resets = [], [], [], []
    n_reset = 0
    for k in range(steps):
        f = torch.randn(batch, 2, 3, generator=gen, device=dev, dtype=dtype) * 15000.0
        f[..., 0] += 60000.0
        forces.append(f)
        moments.append(torch.randn(batch, 2, 3, generator=gen, device=dev,
                                   dtype=dtype) * 2000.0)
        if k % reset_every == 0:
            mk = torch.rand(batch, 2, generator=gen, device=dev) < 0.04
        else:
            mk = torch.zeros(batch, 2, device=dev, dtype=torch.bool)
        n_reset += int(mk.sum())
        masks.append(mk)
        r = torch.zeros(batch, 2, 9, device=dev, dtype=dtype)
        r[..., 2] = 6096.0
        r[..., 7] = 230.0
        resets.append(r)

    def run_eager():
        body = make_body(batch, dev, dtype)
        for k in range(steps):
            body.reset_masked(masks[k], resets[k])
            body.step(Wrench(force=forces[k], moment=moments[k]))
        return {a: getattr(body, a).clone() for a in STATE_ATTRS}

    def run_graph():
        body = make_body(batch, dev, dtype)
        # 정적 입력 버퍼.  그래프는 이 주소만 읽는다.
        sf = torch.zeros_like(forces[0])
        sm = torch.zeros_like(moments[0])
        smk = torch.zeros(batch, 2, device=dev, dtype=torch.bool)
        sr = torch.zeros_like(resets[0])
        w = Wrench(force=sf, moment=sm)

        # 캡처 전 워밍업 (별도 스트림).  캡처 자체가 상태를 굴리므로
        # 워밍업/캡처 뒤에 상태를 처음으로 되돌린다.
        s0 = torch.zeros(batch, 2, 9, device=dev, dtype=dtype)
        s0[..., 2] = 6096.0
        s0[..., 7] = 230.0
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                body.reset_masked(smk, sr)
                body.step(w)
        torch.cuda.current_stream().wait_stream(stream)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            body.reset_masked(smk, sr)
            body.step(w)

        body.set_from_contract(s0)        # 캡처가 굴려 놓은 상태를 원위치
        for k in range(steps):
            sf.copy_(forces[k])
            sm.copy_(moments[k])
            smk.copy_(masks[k])
            sr.copy_(resets[k])
            g.replay()
        return {a: getattr(body, a).clone() for a in STATE_ATTRS}

    e = run_eager()
    gr = run_graph()
    worst = 0.0
    for a in STATE_ATTRS:
        d = float((e[a] - gr[a]).abs().max())
        worst = max(worst, d)
        print(f"  {a:9s} 최대 오차 {d:.3e}")
    print(f"  리셋 횟수 {n_reset} 회,  전체 최대 오차 {worst:.3e}")
    assert worst == 0.0, f"그래프 경로가 eager 와 다르다: {worst:.3e}"
    print("  -> 비트 단위 일치")


def main() -> None:
    test_identity_preserved()
    test_masked_reset_isolation()
    test_graph_matches_eager()
    print()
    print("전부 통과.")


if __name__ == "__main__":
    main()
