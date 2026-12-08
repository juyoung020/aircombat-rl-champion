"""본학습 w512 보상 플러그인.  가중치 파일 plugin: 1.0.

  무승부 벌점: 결판 안 난 판(체력 같은 시간초과, 동시 격추)에 -0.5  (h1 헌터 항)
  사각 사격 가점: 1.5 km 안에서 상대가 나를 못 겨눌 때(상대 ATA > 45 도) 넣은 피해 x 0.2  (판 최대 +0.2)
      -- 사용자 스타일(상대 조준 피하며 쏘기)을 승패를 넘지 않는 작은 가점으로만.  각도 대역은 정하지 않는다.

시간초과는 학습기가 이미 체력으로 승패를 갈라 둔다 -- 여기 TIMEOUT 은 체력이 같은 판뿐이다.
텐서 연산만 (CUDA 그래프 안전), 상태 없음.
"""
import math

MUTUAL = 3
TIMEOUT = 4
W_DRAW = 0.5
W_BLIND = 0.2
BLIND = math.radians(45.0)
RANGE_M = 1500.0


def terms(ctx):
    oc = ctx.outcome
    draw = -W_DRAW * ((oc == MUTUAL) | (oc == TIMEOUT)).to(ctx.zero.dtype)
    dmg = (ctx.prev_opp_h - ctx.h[:, 1]).clamp(min=0.0)
    dmg = dmg * ctx.hp.to(ctx.zero.dtype)
    blind = ((ctx.eng["ata"][:, 1] > BLIND) & (ctx.eng["r"][:, 0] <= RANGE_M)).to(ctx.zero.dtype)
    return draw + W_BLIND * dmg * blind
