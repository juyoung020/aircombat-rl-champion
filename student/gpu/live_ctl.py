"""학습 중 제어 -- 실행 폴더의 `live.json` 하나로 재시작 없이 설정을 바꾼다 (2026-11-26).

`train_gpu` 가 **이터 경계마다** (갱신 뒤 · 다음 롤아웃 전, 그래프 밖) 파일의 (수정 시각, 크기) 를 보고, 바뀌었으면 다시
읽어 칸들을 싣고 진행 로그에 `학습 중 제어 live.json (이터 N): ...` 한 줄을 남긴다.  파일은 지우지 않는다 -- 지금 설정을
적어 두는 자리다.  JSON 이 깨졌거나 값이 틀리면 경고만 찍고 그 칸은 이전 값을 유지한다 (학습은 안 죽인다).  파일을 고쳐
다시 저장하면 그때 다시 읽는다.

    {
      "bots":  {"evader": 4},                       고정 상대 봇 좌석 (교수님 봇 pursuit · lead · circler · evader,
                                                    우리 룰베이스 bt · bt2).  빈 {} = 전부 끔.  자가대전 PFSP 몫에서
                                                    뗀다.  `--bot-seats` 보다 우선.
      "lr": 5e-5                                    Main 학습률 고정 (계단 감쇠 대신).  "off" = 원래 일정으로
      "ent_coef_fixed": 1e-4                        Main 엔트로피 계수 고정 (목표 제어 · `--ent-decay` 끔).  착취자는 그대로
      "ent_target": 1.0                             Main 엔트로피 목표 제어로 되돌림 (그 목표로, 지금 계수에서 이어서).
                                                    둘 다 있으면 고정이 이긴다.  둘 다 없으면 손대지 않는다.
      "absorb_alt": 18500 | "off"                   돌고 있는 흡수의 고도 조건 (`--absorb-alt` 와 같은 값)
      "ent_floor_h": 0.35                           엔트로피 안전장치 바닥 (기본 `ENT_FLOOR_H`)
      "ent_guard_target": 0.4                       안전장치가 바꿔 넣는 목표 (기본 `ENT_GUARD_TARGET`)
    }

엔트로피 안전장치 (`Live.guard`, 이터 경계마다): `ent_coef_fixed` 로 고정된 Main 의 엔트로피 H (`_ent_true`) 최근
`GUARD_WIN` 이터 평균이 `ent_floor_h` 아래로 내려가면 목표 제어 (`ent_guard_target`) 로 바꾸고 로그 한 줄.  H 가 다시
올라가도 고정으로 돌아가지 않는다 -- 사람이 live.json 을 고쳐 저장하면 (다시 읽히면) 그 칸대로 다시 싣는다.

칸은 전부 "지금 이 상태로" 라는 뜻이라 여러 번 실어도 같다.  그래서 이어받기 첫 이터에도 파일을 그대로 다시 싣는다
(봇 좌석 · 엔트로피 모드는 체크포인트에 안 남는다).
"""
from __future__ import annotations

import json
from pathlib import Path

#: 아는 칸 -- 모르는 칸은 경고만 (오타를 조용히 넘기지 않게).  `_` 로 시작하는 칸은 메모로 둔다
KEYS = ("lr", "bots", "ent_coef_fixed", "ent_target", "absorb_alt", "ent_floor_h", "ent_guard_target",
        "rival_active", "rival_replay", "rival_pin", "rival_heavy", "self_seats", "rival_halving", "exp_keep_own", "exp_to_rival",
        "exp_release_loss", "exp_found_max_it")   # 11-30: 상대 풀 교체 크기 · 쉬운 상대 리플레이 몫 (다음 교체 때 반영)
#: 엔트로피 안전장치 기본값 -- 바닥 H · 바꿔 넣는 목표 · 평균 창 (이터)
ENT_FLOOR_H = 0.35
ENT_GUARD_TARGET = 0.4
GUARD_WIN = 5


class Live:
    def __init__(self, run_dir) -> None:
        self.path = Path(run_dir) / "live.json"
        self._stamp = None
        #: 마지막으로 읽은 설정 (안전장치 바닥 · 목표를 여기서 본다)
        self.cfg: dict = {}
        #: Main 엔트로피 H 최근 `GUARD_WIN` 이터
        self._h: list[float] = []

    def poll(self) -> dict | None:
        """바뀌었으면 (처음 이터에는 있기만 하면) 설정 -- 아니면 None."""
        try:
            st = self.path.stat()
            stamp = (st.st_mtime_ns, st.st_size)
        except OSError:
            return None
        if stamp == self._stamp:
            return None
        self._stamp = stamp
        try:
            cfg = json.loads(self.path.read_text(encoding="utf-8") or "{}")
            if not isinstance(cfg, dict):
                raise ValueError("맨 바깥이 객체 ({...}) 가 아니다")
        except (OSError, ValueError) as e:
            print(f"    ⚠ live.json 을 못 읽었다 -- 이전 설정 유지: {e}", flush=True)
            return None
        unk = [k for k in cfg if k not in KEYS and not str(k).startswith("_")]
        if unk:
            print(f"    ⚠ live.json 의 모르는 칸 {unk} -- 무시 (아는 칸 {KEYS})", flush=True)
        self.cfg = cfg
        return cfg

    def _num(self, key: str, dflt: float) -> float:
        try:
            return float(self.cfg.get(key, dflt))
        except (TypeError, ValueError):
            return dflt

    def reset_guard(self) -> None:
        """고정 계수를 (다시) 실을 때 -- H 창을 비워 새로 `GUARD_WIN` 이터를 본다."""
        self._h.clear()

    def guard(self, m, it: int) -> str | None:
        """이터 경계마다 한 번.  `m` = Main 모델.  live.json 고정 계수 모드에서 H 평균이 바닥 아래면 목표 제어로 바꾸고 그 줄을
        돌려준다 (아니면 None)."""
        h = getattr(m, "_ent_true", None)
        if h is None:
            return None
        self._h = (self._h + [float(h)])[-GUARD_WIN:]
        if not (getattr(m, "_live_ent", False) and getattr(m, "_ent_fixed", False)):
            return None
        floor = self._num("ent_floor_h", ENT_FLOOR_H)
        tgt = self._num("ent_guard_target", ENT_GUARD_TARGET)
        if len(self._h) < GUARD_WIN:
            return None
        mean = sum(self._h) / len(self._h)
        if mean >= floor:
            return None
        c = m.ent_coef
        m._ent_fixed, m._live_ent_target = False, tgt
        return (f"    🔴 엔트로피 안전장치 (이터 {it:,}): Main H 최근 {GUARD_WIN} 이터 평균 {mean:.3f} < 바닥 {floor:g} -- "
                f"고정 계수 {c:g} -> 목표 제어 {tgt:g} (되돌리려면 live.json 을 고쳐 저장)")
