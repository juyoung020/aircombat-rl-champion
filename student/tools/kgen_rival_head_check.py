"""공유 정책 라이벌 머리 (`share_rival.ShareActor._head`) 생성 커널 시험 -- 좌석 재배치로 구간 행 수가 바뀌는 길.

11-26 본학습 (65,472 환경) 이 재배치 뒤 첫 롤아웃에서 죽었다: 연속 머리의 `last_d` 를 `_head` 안에서 다시 걸었는데 생성
커널은 파이썬이 안 돌아 옛 크기 (682 행) 가 남고 `league.foe_deltas` 가 새 구간 (1,364 행) 에 덮다 모양 오류.  작은 학습 경로
시험은 라이벌 구간 크기가 안 바뀌어 못 잡았다 -- 여기서는 같은 라이벌 객체를 행 수를 바꿔 가며 (본학습 크기 포함) 부르고
torch 판 (`apply` 앞의 같은 객체 사본) 과 행동 · `last_d` 를 비트로 댄다.

    cd student && PYTHONUTF8=1 python tools/kgen_rival_head_check.py [공유 정책 폴더 ...]
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_cap  # noqa: E402

gpu_cap.cap()
import torch  # noqa: E402

import gpu.train_gpu  # noqa: E402,F401  -- 학습 기본 환경 변수 (행동 격자 q27 -- 머리의 `_map`)
from gpu import kgen as KG  # noqa: E402
import share_rival as SR  # noqa: E402

dirs = sys.argv[1:] or ["C:/aircombat-ab/hunt/v10pbt/rivals/policy_01_share",
                        "C:/aircombat-ab/hunt/v10pbt/rivals/policy_02_share"]
SIZES = (682, 1364, 682, 1705, 24, 30, 12, 42, 1364)
bad = 0
for d in dirs:
    sd = SR.load_sd(Path(d))
    a = SR.ShareActor(sd, "cuda")                      # 생성 커널을 달 것
    ref = SR.ShareActor(sd, "cuda")                    # torch 판 그대로
    dim = a.layers[0][1].shape[1]
    g = torch.Generator(device="cuda")
    g.manual_seed(7)
    x0 = torch.randn(SIZES[0], dim, device="cuda", generator=g)
    a.act_rows(x0)                                     # `apply` 앞의 첫 호출 (흩뜨리기 예열) -- 연속이면 last_d 가 생긴다
    ref.act_rows(x0)
    a._head = KG.Gen(a._head, objs=[a], name="share_head_t", verify=True, only={0: {"last_d", "_map"}}, n_arg=0)
    for m in SIZES:
        x = torch.randn(m, dim, device="cuda", generator=g) * 3.0
        ya, yr = a.act_rows(x), ref.act_rows(x)
        ok = torch.equal(ya, yr)
        if a.continuous:
            ok = ok and a.last_d.shape == ref.last_d.shape and torch.equal(a.last_d, ref.last_d)
        if not ok:
            bad += 1
        print(f"  {Path(d).name} 머리 {a.head:6s} 행 {m:5d}: {'같음' if ok else '갈림'}"
              + (f"  last_d {tuple(a.last_d.shape)}" if a.continuous else ""))
    if a._head.off:
        bad += 1
        print(f"  {Path(d).name}: 생성 커널이 물러섰다 -- {a._head.off}")
print("통과" if bad == 0 else f"실패 ({bad})")
sys.exit(int(bad > 0))
