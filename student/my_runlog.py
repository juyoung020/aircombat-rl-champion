"""실행 기록 -- 학습 뷰어가 읽는 파일을 남긴다.

한 실행이 폴더 하나다.  판이 끝날 때마다 `episodes_<worker>.jsonl` 에 한 줄이
붙고, 표본으로 뽑힌 판은 `replays/` 에 궤적 하나가 떨어진다.  SB3 스칼라는
`my_network.build` 가 붙이는 로거가 같은 폴더의 `progress.json` 에 쌓는다.

**표준 라이브러리만 쓴다.**  `my_network.py` 가 이 모듈을 임포트하고, 그
`my_network.py` 는 채점 경로(`policy.py` -> `my_network.load`)에서도 임포트된다.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

#: 실행 폴더에 남길 궤적 수.  넘으면 오래된 것부터 지운다.
#:
#: 궤적 줄기가 **좌석 수만큼** 늘었으므로 (`gpu/vec.GpuVec` 의 `replay_env="seats"`)
#: 이 상한을 그대로 두면 한 좌석당 남는 개수가 48 분의 1 로 줄어든다.  쓰는 쪽이
#: `RunLog(..., keep=...)` 로 좌석 수에 맞춰 올린다 (`train_gpu` 가 좌석당 10 판).
#: 실측 파일 크기는 판당 240 KB 라 (200 s 판, `REPLAY_FRAMES` 2,000), 480 개면
#: 약 115 MB 다 -- 로컬 디스크로 감당되는 크기다.
REPLAY_KEEP = 200
#: 🔴 **못 박은 궤적**의 상한.  위 상한과 **따로** 센다.
#:
#: `ace` 는 이 프로젝트에서 가장 중요한 바깥 기준인데 좌석이 48 중 6 뿐이라,
#: 같은 줄에 세워 두면 자가대전 궤적에 밀려 먼저 사라진다.  못 박은 것은 자기들끼리만
#: 경쟁한다 -- 6 좌석 x 10 판.
REPLAY_PIN_KEEP = 60
#: 🔴 **착취자 실행 하나가 남길 궤적 수** (2026-09-19).
#:
#: 착취자 궤적은 `runs/<Main>/exp_<성향>/replays/` 에 **실행별로 따로** 쌓인다
#: (`gpu/vec.GpuVec.exp_replay_env` · `train_gpu._Episodes.push_exp`).  Main 것과
#: 폴더가 갈려 있으므로 상한도 따로 센다.
#:
#: **근거 -- 전체 예산을 늘리지 않는다.**  리플레이 하나가 약 237 KB 라
#: 착취자 3 종이 붙으면 실행 폴더가 쉽게 네 배가 된다.  그래서 착취자를 더하는
#: 대신 **Main 쪽 좌석당 몫을 10 -> 6 으로 줄였다** (`train_gpu._Episodes`).
#: 지금 설정(좌석 48 = Main 45[ace 6 포함] + 착취자 3)에서
#:
#:     전   Main 비-못박음 10x39 = 390 + 못박음 60            = 450 개 (약 104 MB)
#:     후   Main 비-못박음  6x39 = 234 + 못박음 60 + 착취자 3x8 = 318 개 (약  74 MB)
#:
#: 즉 착취자 궤적이 생기면서 **파일 수와 용량이 오히려 준다.**  사용자가
#: "너무 많아서 안 보인다" 며 390 개를 비운 직후라, 늘리는 쪽으로 가지 않는다.
#: 성향당 8 개인 이유: 재생 탭 목록이 한눈에 들어오는 길이이고, 한 성향의
#: 좌석 5 개는 같은 정책·같은 보상이라 여러 개를 남겨도 보이는 것이 같다.
#: 못 박는 것은 없다 -- 착취자의 상대는 언제나 얼린 Main 하나뿐이다.
REPLAY_EXP_KEEP = 8
#: 못 박은 궤적 파일 이름의 꼬리.  뷰어는 이름을 `ep_<러너>_<판>_<결과>` 로 읽으므로
#: (`viewer/server.py` 의 `bits[3]`) 뒤에 한 칸 더 붙어도 화면은 그대로다.
PIN_SUFFIX = "pin"
# 한 판에서 들고 있을 프레임 상한 (메모리).  **학습 판 길이를 다 덮어야 한다.**
# 2500 (= 125 s) 은 판이 120 s 이던 때 값이라, 판을 200 s(`my_env_config.TRAIN_T_MAX`)로 늘린 뒤
# 모든 시간초과 리플레이가 125 s 에서 끊기고 125 s 뒤에 결판난 격추·사망 판도 결말 없이 끝났다
# (2026-09-16, 최근 200 개 중 50 개).  200 s x 20 Hz = 4,000 에 여유를 둔다.  이 모듈은 표준
# 라이브러리만 쓰므로 TRAIN_T_MAX 를 임포트하지 않는다 -- 판 길이를 바꾸면 여기도 바꾼다.
REPLAY_MAX_STEPS = 4200
REPLAY_FRAMES = 2000       # 파일에 남길 프레임 상한.  넘으면 균등 솎아낸다 (200 s 판이면 0.1 s 간격)

#: 궤적 한 프레임의 열.  뷰어와 공유하는 유일한 규격이다.
FRAME_COLS = ("t",
              "own_x", "own_y", "own_h", "own_phi", "own_theta", "own_psi",
              "opp_x", "opp_y", "opp_h", "opp_phi", "opp_theta", "opp_psi",
              "own_health", "opp_health", "in_wez", "opp_in_wez", "track_time",
              # 양쪽이 그 스텝에 무엇을 눌렀나.  `a` 는 Discrete(9) 인덱스,
              # `dh`/`dv` 는 그것이 뜻하는 기수[도]·속도[kt] 델타.
              # 상대가 스크립트 봇이면 `opp_*` 는 null (봇은 인덱스를 거치지 않는다).
              "own_a", "own_dh", "own_dv", "opp_a", "opp_dh", "opp_dv",
              # 기체가 실제로 먹은 조종입력.  정책이 내는 것이 아니라 **오토파일럿이**
              # 기수/속도 목표를 좇아 만드는 것이다 (`core/aircraft.py:88-96`).
              # 에일러론/엘리베이터/러더 -1~1, 스로틀 0~1.
              # GPU 경로에서는 `combat_plant.FullDynamics.ap_cmd` 가 정확히 이 값이다
              # (`gpu/vec.REPLAY_COLS`).  FLCS 의 라디안 타면 위치가 아니다.
              "own_ail", "own_ele", "own_rud", "own_thr",
              "opp_ail", "opp_ele", "opp_rud", "opp_thr")


def new_run(root, seed: int) -> Path:
    """새 실행 폴더.  `latest.txt` 에 이름을 적어 뷰어의 기본 선택이 되게 한다."""
    root = Path(root)
    run = root / f"s{seed}_{time.strftime('%Y%m%d-%H%M%S')}"
    (run / "replays").mkdir(parents=True, exist_ok=True)
    (root / "latest.txt").write_text(run.name, encoding="utf-8")
    return run


def write_json(path, obj, indent: int | None = None) -> None:
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=indent,
                                     separators=None if indent else (",", ":")),
                          encoding="utf-8")


class RunLog:
    """워커 하나가 쓰는 기록.  러너마다 파일을 따로 연다.

    `my_env_config.VEC` 가 `"subproc"` 이면 워커가 별도 프로세스다.  윈도우에서는
    한 파일에 여러 프로세스가 붙여쓸 때 줄이 섞일 수 있으므로 나눠 쓴다.
    """

    def __init__(self, run_dir, worker: int = 0, keep: int | None = None,
                 pin_keep: int | None = None) -> None:
        self.dir = Path(run_dir)
        self.worker = worker
        self.keep = int(keep) if keep else REPLAY_KEEP
        self.pin_keep = int(pin_keep) if pin_keep else REPLAY_PIN_KEEP
        (self.dir / "replays").mkdir(parents=True, exist_ok=True)
        rows = self.dir / f"episodes_{worker}.jsonl"
        # 이어받은 실행이면 판 번호를 이어서 센다.  0 부터 다시 세면 리플레이 파일 이름
        # (`ep_<러너>_<판>_<결과>.json`)이 앞 구간의 것과 겹쳐 덮어쓰고, 뷰어가 이름으로 짝짓는
        # 판 기록(시간·보상)이 다른 판 것으로 붙는다 (2026-09-16).  `trim` 이 체크포인트
        # 뒤 줄을 먼저 지우므로 줄 수가 곧 이어 쓸 번호다.
        # 다만 `trim` 이 지운 줄의 리플레이 파일은 남아 있을 수 있어, 남은 파일의 번호보다도 크게 잡는다.
        try:
            self.ep = sum(1 for line in rows.open(encoding="utf-8") if line.strip())
        except OSError:
            self.ep = 0
        for p in (self.dir / "replays").glob(f"ep_{worker}_*.json"):
            try:
                self.ep = max(self.ep, int(p.name.split("_")[2]) + 1)
            except (IndexError, ValueError):
                pass
        self._rows = rows.open("a", encoding="utf-8")

    def episode(self, row: dict, frames: list | None = None,
                stride: int | None = None, pin: bool = False) -> None:
        """판 하나를 기록한다.  `frames` 가 있으면 표본 규칙에 따라 궤적도 남긴다.

        `stride` 는 부르는 쪽이 이미 솎아 놓았을 때의 간격이다 (프레임을 32 칸
        리스트로 만드는 비용이 커서, 궤적 줄기가 48 개가 된 뒤로는 부르는 쪽이
        먼저 솎는다).  없으면 여기서 솎는다.
        `pin` 이면 **따로 센 상한**으로 보관한다 (`REPLAY_PIN_KEEP`) -- `ace` 용이다.
        """
        row = dict(ts=round(time.time(), 3), worker=self.worker, ep=self.ep, **row)
        if frames:
            row["replay"] = self._replay(row, frames, stride, pin)
        self._rows.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._rows.flush()
        self.ep += 1

    def close(self) -> None:
        if not self._rows.closed:
            self._rows.close()

    # -- 궤적 ----------------------------------------------------------------

    def _replay(self, row: dict, frames: list, stride: int | None = None,
                pin: bool = False) -> str:
        """판 하나의 궤적.  **부르는 쪽이 고른 판만** 여기로 온다.

        CPU 러너 경로는 판이 드물어(200k 스텝에 130~400 개) 내려오는 대로 다 남겼고,
        GPU 경로는 `train_gpu.EP_PER_ITER` 와 대표 좌석 규칙으로 먼저 골라서 준다.
        어느 쪽이든 폴더에 쌓이는 수는 `_prune` 이 `REPLAY_KEEP`/`REPLAY_PIN_KEEP` 으로 막는다.

        프레임은 `REPLAY_FRAMES`(2,000) 이하로 균등하게 솎는다.  200 s 판이 20 Hz 에서
        4,000 프레임이므로 stride 2 가 되고, 실측 파일 크기는 판당 **237 KB**다
        (2026-09-18 `runs/g0probe/replays` 390 개의 중앙값.  `FRAME_COLS` 가 32 열이다).
        """
        if not stride:
            stride = max(1, -(-len(frames) // REPLAY_FRAMES))  # 올림 나눗셈
            frames = frames[::stride]
        name = (f"ep_{self.worker}_{self.ep:05d}_{row.get('outcome') or 'na'}"
                + (f"_{PIN_SUFFIX}" if pin else "") + ".json")
        tmp = self.dir / "replays" / (name + ".tmp")
        write_json(tmp, {"meta": row, "cols": list(FRAME_COLS), "stride": stride,
                         "frames": frames})
        tmp.replace(self.dir / "replays" / name)             # 반쪽 파일이 보이지 않게
        # 11-29: 파일마다 폴더 전체를 훑던 정리 (2,000 여 개 glob · stat -- 10 이터마다 0.5 ~ 2 s 튐) 를 32 개마다 한 번
        self._n_written = getattr(self, "_n_written", 0) + 1
        if self._n_written % 32 == 1:
            self._prune()
        return name

    def _prune(self) -> None:
        """오래된 궤적부터 지운다.  표본을 잘못 잡으면 용량이 금방 커진다.

        **러너 전부가 같은 폴더를 정리한다.**  `glob` 과 `stat` 사이에 다른 러너가
        그 파일을 지우면 `FileNotFoundError` 로 러너가 죽고, 학습 전체가 `EOFError` 로
        끝난다 -- 러너 24 실행(2026-09-16, 35 만 스텝, 리플레이가 `REPLAY_KEEP` 에
        닿은 직후)이 그렇게 죽었다.  사라진 파일은 건너뛴다.

        🔴 **못 박은 것(`_pin`)은 따로 센다.**  같은 줄에 세우면 좌석이 6 개뿐인
        `ace` 궤적이 자가대전 42 좌석에 밀려 먼저 사라진다 -- 그러면 "왜 못 잡는지"
        를 보려고 남기는 궤적이 정확히 그 상대에게만 없다.
        """
        got, pinned = [], []
        for p in (self.dir / "replays").glob("ep_*.json"):
            try:
                (pinned if p.stem.endswith("_" + PIN_SUFFIX)
                 else got).append((p.stat().st_mtime, p))
            except OSError:
                pass                        # 다른 러너가 방금 지웠다
        for lst, cap in ((got, self.keep), (pinned, self.pin_keep)):
            if cap < 1 or len(lst) <= cap:
                continue
            lst.sort(key=lambda t: t[0])
            for _, p in lst[:-cap]:
                try:
                    p.unlink()
                except OSError:
                    pass
