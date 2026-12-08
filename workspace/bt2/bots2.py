"""v2 개발용 봇 등록: bt2dev.RuleBT2 (my_bt2 의 개발 사본) 를 쓰고, PARAMS 로 값만 덮어쓴다.
PARAMS: tactic, module, DIVE 의 키 (소문자), 모듈 상수 (대문자), 그 밖은 bt.X 로 넘긴다."""
import copy
import importlib

from aircombat_gym.wvr.baselines import BY_NAME, Bot

PARAMS = {}
_ORIG = {}


def _module():
    name = PARAMS.get("module", "bt2dev")
    B = importlib.import_module(name)
    if name not in _ORIG:
        _ORIG[name] = {k: copy.deepcopy(v) for k, v in vars(B).items() if k.isupper()}
    for k, v in _ORIG[name].items():                      # 작업 프로세스는 설정을 바꿔 가며 다시 쓰인다 -- 매번 원래 값에서
        cur = getattr(B, k)
        if k in ("PROFILES", "FORCED"):
            continue
        if isinstance(cur, dict):                         # 제자리에서 되돌린다 (PROFILES 가 같은 dict 를 가리킨다)
            cur.clear()
            cur.update(copy.deepcopy(v))
        else:
            setattr(B, k, copy.deepcopy(v))
    for k, v in PARAMS.items():
        if k.isupper() and k in _ORIG[name]:
            setattr(B, k, tuple(v) if isinstance(v, list) else v)
        elif k in B.DIVE:
            B.DIVE[k] = v
        else:
            for pre, dn in (("hf_", "DIVE_HF"), ("h_", "DIVE_H"), ("p_", "DIVE_P"), ("e_", "DIVE_E"), ("f_", "DIVE_F")):
                if k.startswith(pre) and hasattr(B, dn) and k[len(pre):] in getattr(B, dn):
                    getattr(B, dn)[k[len(pre):]] = v
                    break
    if "lb0" in PARAMS:                                   # 수평 접근 값: lb0..lb5 (1200..8000 m 의 비낌 각도), lv 속도, lg 이득
        B.LEVEL_BETA_DEG = tuple(float(PARAMS[f"lb{i}"]) for i in range(6))
        B.LEVEL_V_KT = float(PARAMS.get("lv", B.LEVEL_V_KT))
        B.LEVEL_GAIN = float(PARAMS.get("lg", B.LEVEL_GAIN))
    return B


class DV(Bot):
    name = "dv"

    def __init__(self):
        B = _module()
        self.bt = getattr(B, "RuleBT3", None or getattr(B, "RuleBT2", None))(tactic=PARAMS.get("tactic", "auto"))

    def reset(self):
        self.bt.reset()

    def act(self, info=None, obs=None):
        h, v = self.bt.act(obs)
        return (h, v, 0.0)


BY_NAME.setdefault(DV.name, DV)


class M3(Bot):
    """v3 개발판 (앞을 내다보는 교전).  PARAMS 는 mpc.TUNE 덮어쓰기."""
    name = "m3"

    def __init__(self):
        import sys
        sys.path.insert(0, r"C:\aircombat-ab\bt3")
        import mpc
        self.bt = mpc.MPC(tune={k: v for k, v in PARAMS.items() if k in mpc.TUNE})

    def reset(self):
        self.bt.reset()

    def act(self, info=None, obs=None):
        h, v = self.bt.act(obs)
        return (h, v, 0.0)


BY_NAME.setdefault(M3.name, M3)


try:
    import probe  # noqa: F401,E402
except ImportError:
    pass
