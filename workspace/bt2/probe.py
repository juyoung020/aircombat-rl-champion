"""v4 실험 1: 학습 모델이 무엇을 보고 넘기는가.  봇 = my_bt3 dive_p 접근 (헌터 값), 강하 시점에서 PARAMS["probe"] 대로:
  dive  보통 강하 (대조)          none  강하 안 하고 바로 조준
  fake  반대로 -72 도까지 감기만 하고 넘기지 않음     weave  4 초 동안 1 초마다 좌우 +-30 명령
  slow  강하 안 하고 4 초 동안 속도 -20 씩
"""
import math

from aircombat_gym.wvr.baselines import BY_NAME, Bot

import bots2


class Probe(Bot):
    name = "pr"

    def __init__(self):
        B = bots2._module()
        self.B = B
        self.bt = B.RuleBT3(tactic=bots2.PARAMS.get("tactic", "dive_p"))
        self.reset()

    def reset(self):
        self.bt.reset()
        self.bt.ev = []
        self.trig = None
        self.dv = None
        self.away = 1.0
        self.k = 0

    def act(self, info=None, obs=None):
        bt, mode = self.bt, bots2.PARAMS.get("probe", "dive")
        if mode == "mirror":
            return self._mirror(obs)
        if mode == "deny":
            return self._deny(obs)
        h, v = bt.act(obs)
        self.k = bt.k
        vt = bots2.PARAMS.get("vt")
        if vt is not None and self.trig is not None:
            vk = math.sqrt(float(obs[3]) ** 2 + float(obs[4]) ** 2 + float(obs[5]) ** 2) / 0.514444
            v = 20.0 if vk < vt else -20.0
        t = bt.k / 20.0
        if self.trig is None and bt.mode == "DIVE":
            self.trig = t
            bt.ev.append(("trig", t))
            if mode in ("none", "weave", "slow"):
                bt.mode, bt.dived = "TRACK", True
        if self.trig is None or mode in ("dive", "none"):
            return (h, v, 0.0)
        dt = t - self.trig
        if mode == "fake":
            if bt.mode == "DIVE" and bt.dive.phase in ("FLICK", "PUSH"):
                bt.mode, bt.dived = "TRACK", True
                bt.ev.append(("fake_end", t))
            return (h, v, 0.0)
        if mode == "weave" and dt < 4.0:
            return ((30.0 if int(dt) % 2 == 0 else -30.0), v, 0.0)
        if mode == "slow" and dt < 4.0:
            return (h, -20.0, 0.0)
        return (h, v, 0.0)


    def _mirror(self, obs):
        """정면 접근, 상대가 뱅크 thr 도를 넘기면 (거리 r_max 안) 바로 강하 -> 끝나면 3 차원 조준."""
        bt, B, P = self.bt, self.B, bots2.PARAMS
        if getattr(self, "dv", None) is None and self.trig is None:
            h, v = bt.act(obs)
            me = [float(x) for x in obs[0:15]]
            foe = [float(x) for x in obs[15:30]]
            r = math.hypot(me[0] - foe[0], me[1] - foe[1])
            if abs(math.degrees(foe[9])) > P.get("thr", 100.0) and r < P.get("r_max", 4000.0) and bt.k > 200:
                lead = B._geometry(me, foe)[2]
                self.trig = bt.k / 20.0
                bt.ev.append(("trig", self.trig))
                import dive2
                self.dv = dive2.Dive2(1.0 if lead >= 0 else -1.0, P.get("n_push", 118), P.get("ret_cmd", 3.5))
            return (h, v, 0.0)
        if self.dv is not None:
            bt.k += 1
            cmd, st = self.dv.step([float(x) for x in obs[0:15]])
            if st == "run":
                return (cmd, 20.0, 0.0)
            bt.ev.append((st, bt.k / 20.0))
            self.dv = None
            bt.tactic, bt.P, bt.mode, bt.dived, bt.side = "dive_p", B.DIVE_P, "TRACK", True, bt.side or 1.0
        h, v = bt.act(obs)
        return (h, v, 0.0)

    def _deny(self, obs):
        """정면 접근 -> 상대가 넘기면 deny_s 초 급선회로 원뿔 밖 -> 그 뒤 끝까지 선회전 (기수를 상대에게, 속도 vf)."""
        bt, B, P = self.bt, self.B, bots2.PARAMS
        me = [float(x) for x in obs[0:15]]
        foe = [float(x) for x in obs[15:30]]
        r, bearing, lead, r_dot = B._geometry(me, foe)
        vk = math.sqrt(me[3] ** 2 + me[4] ** 2 + me[5] ** 2) / 0.514444
        if self.trig is None:
            h, v = bt.act(obs)
            if abs(math.degrees(foe[9])) > P.get("thr", 100.0) and r < P.get("r_max", 4000.0) and bt.k > 200:
                self.trig = bt.k / 20.0
                bt.ev.append(("trig", self.trig))
                self.away = -1.0 if lead >= 0 else 1.0
            elif bt.passed:                                  # 상대가 안 넘기고 지나갔다 -- 바로 선회전
                self.trig = -1.0
            else:
                return (h, v, 0.0)
        bt.k += 1
        t = bt.k / 20.0
        if self.trig > 0 and t - self.trig < P.get("deny_s", 3.0):
            return (30.0 * self.away, 20.0, 0.0)
        cmd = max(-30.0, min(30.0, math.degrees(lead) * P.get("fg", 3.0)))
        return (cmd, 20.0 if vk < P.get("vf", 480.0) else -20.0, 0.0)


BY_NAME.setdefault(Probe.name, Probe)
