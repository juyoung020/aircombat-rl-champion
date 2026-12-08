"""헌터 1 보상 플러그인: 결판이 안 난 판(체력 같은 시간초과, 동시 격추)에 -0.5.

시간초과는 학습기가 이미 체력으로 승패를 갈라 둔다 -- 여기 TIMEOUT 은 체력이 같은 판뿐이다.
"""
MUTUAL = 3
TIMEOUT = 4
DRAW = 0.5


def terms(ctx):
    oc = ctx.outcome
    bad = ((oc == MUTUAL) | (oc == TIMEOUT)).to(ctx.zero.dtype)
    return -DRAW * bad
