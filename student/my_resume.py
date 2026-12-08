"""학습 재개 -- 끊긴 실행을 이어 받는다.

    my_train.cmd --resume                     가장 최근 체크포인트에서 이어서
    my_train.cmd --resume s0_20260915-194612  그 실행에서 이어서

환경변수 `RESUME` 으로 받고, `my_run.py` 가 `--resume` 을 그 변수로 옮겨 준다.

## 무엇을 남기나

`train.py` 가 남기는 `results/s<시드>/policy_net.zip` 은 **끝까지 돌았을 때만**
쓰므로 "끊긴 지점"이 아니다.  그래서 여기서 따로 남긴다.

    <run>/last.zip     정책 + 옵티마이저 + num_timesteps  (SB3 가 통째로 넣는다)
    <run>/pool.pt      셀프플레이 슬롯의 가중치·전적·Elo  (`my_selfplay.Pool.publish`)
    <run>/last.json    사람이 읽는 요약 -- 스텝, 이터, 시각

이 셋이 없으면 재개가 "워밍스타트"로 퇴화한다 -- 옵티마이저 모멘텀이 0 이고,
이터가 1 부터 다시 세고, 상대 여섯이 사라진 채로 다시 시작한다.

## 견고하게

- **임시 파일에 쓰고 갈아끼운다.**  저장 도중에 창을 닫아도 지난 체크포인트가
  남는다.  그냥 덮어쓰면 반쯤 쓰인 zip 이 남아 다음 재개가 통째로 죽는다.
- **저장은 `_PoolBridge.step_wait` 에서** 불린다 (`my_network`).  판이 끝나기를
  기다리지 않으므로, 한 판이 4,000 스텝인 지금도 `EVERY_IT` 이터마다 정확히 남는다.
- **이 모듈은 CPU 러너 경로(`train.py`) 전용이다.**  GPU 경로(`gpu/train_gpu.py`)는
  여기를 안 쓰고 자기 `SAVE_EVERY_IT` 로 따로 저장한다 (`my_run.py` 머리말 참고).
- `runs/` 를 지우면 체크포인트도 같이 사라진다.  실행 폴더가 곧 체크포인트다.
"""
from __future__ import annotations

import atexit
import json
import os
import signal
import time
from pathlib import Path

import torch
from stable_baselines3.common.save_util import load_from_zip_file

#: 체크포인트 간격 [**이터**].  스텝이 아니다 -- `my_network.iters_of` 주석 참고.
#: 10 은 옛 3.6 만 스텝과 같다 (러너 28 x `my_network.N_STEPS` 128 = 3,584 스텝 x 10).
#: **GPU 경로는 이 값을 안 본다** -- 거기는 `gpu/train_gpu.SAVE_EVERY_IT` 가 따로 있다.
EVERY_IT = 10
LAST = "last.zip"
NOTE = "last.json"

#: 멈추라는 신호.  `my_run.py` 가 이 파일을 만들면 학습이 **스스로 저장하고** 끝난다.
#: 강제 종료(`taskkill /F`)로는 저장할 틈이 없어 체크포인트가 늘 뒤처졌고, 그
#: 뒤처진 만큼을 `trim` 이 잘라내야 했다.  멈출 때 저장하면 잘라낼 것이 안 생긴다.
STOP_F = Path(__file__).resolve().parent / ".stop"

_model = None
_dir: Path | None = None
_next_at = 0


def wanted(runs_dir: Path) -> Path | None:
    """`RESUME` 이 가리키는 실행 폴더.  없거나 이어받을 것이 없으면 `None`.

    이름을 줬는데 그 폴더에 체크포인트가 없으면 **조용히 새 실행으로 가지 않고**
    소리를 낸다 -- 이어 붙일 생각으로 띄운 학습이 처음부터 도는 것이 제일 나쁘다.
    """
    want = (os.environ.get("RESUME") or "").strip()
    if not want:
        return None
    if want.lower() in ("1", "latest", "true", "last"):
        got = sorted((d for d in runs_dir.glob("s*") if (d / LAST).is_file()),
                     key=lambda d: (d / LAST).stat().st_mtime, reverse=True)
        if got:
            return got[0]
        print(f"    RESUME={want} 인데 {runs_dir} 에 {LAST} 가 없다 -- 새로 시작한다",
              flush=True)
        return None
    d = runs_dir / want
    if (d / LAST).is_file():
        return d
    raise SystemExit(f"RESUME={want} -- {d / LAST} 가 없다.  "
                     f"이어받을 실행: "
                     f"{[x.name for x in runs_dir.glob('s*') if (x / LAST).is_file()]}")


def steps_in(run_dir: Path | None) -> int:
    """이어받을 실행이 어디까지 갔나.  `last.json` 만 읽는다 -- 러너를 만드는
    시점에는 아직 학습기가 없어서 `num_timesteps` 를 못 본다."""
    if run_dir is None:
        return 0
    try:
        return int(json.loads((run_dir / NOTE).read_text(encoding="utf-8"))["steps"])
    except (OSError, ValueError, KeyError):
        return 0


def trim(run_dir: Path, steps: int) -> dict:
    """실행 폴더를 **체크포인트 시점 그대로** 되돌린다.

    재개의 규칙은 하나다: *실행 폴더는 체크포인트가 찍힌 순간의 상태여야 한다.*
    가중치·옵티마이저·상대풀은 `restore` 가 그렇게 만드는데, 기록 파일은 그냥
    두면 체크포인트 **이후**의 줄이 남는다.  체크포인트는 `EVERY_IT`(10) 이터마다인데
    `progress.json` 은 **이터마다** 쓰이기 때문이다 -- 그 사이에 9 줄이 더 쌓인다.

    남겨 두면 곡선이 그 구간에서 뒤로 되돌아갔다 다시 온다 -- 실측으로
    159,728 -> 155,512, 160,632 -> 160,512 두 곳이 그렇게 접혀 있었다.  그 줄들은
    **이어받지 않은 가중치가 만든 것**이라 곡선에 남을 자격이 없다.

    이것이 "나중에 고치는 패치"가 아니라 재개 절차의 일부인 이유가 그것이다.
    기록 파일을 열기 전에 부르므로, 이어 쓰기 시작할 때 파일의 마지막 줄이 곧
    체크포인트 지점이다 -- x 는 구조적으로 단조 증가한다.

    판 기록도 같이 자른다 -- 그것도 `step` 을 x 좌표로 쓴다.
    """
    cut = {}
    for f in [run_dir / "progress.json", *sorted(run_dir.glob("episodes_*.jsonl"))]:
        if not f.is_file():
            continue
        key = "time/total_timesteps" if f.name == "progress.json" else "step"
        keep, dropped = [], 0
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                if int(json.loads(line).get(key, 0)) <= steps:
                    keep.append(line)
                else:
                    dropped += 1
            except ValueError:
                dropped += 1
        if dropped:
            # 다 지웠으면 빈 파일로 -- 빈 줄 하나를 남기면 줄마다 json.loads 하는 쪽이 깨진다
            f.write_text("\n".join(keep) + ("\n" if keep else ""), encoding="utf-8")
            cut[f.name] = dropped
    return cut


def repair(run_dir: Path) -> dict:
    """이미 접혀 있는 기록을 편다.

    `trim` 이 생기기 전에 재개한 실행은 곡선이 뒤로 접혀 있다 (실측:
    159,728 -> 155,512).  접힌 밴드에는 같은 x 가 두 벌 있는데, **앞의 것은
    이어받지 않은 가중치가 만든 것**이라 버릴 쪽이다.

    그래서 뒤에서부터 훑어 "뒤에 나오는 모든 x 보다 작은" 줄만 남긴다.  남는
    것은 각 밴드의 **나중 것**이고, 결과는 항상 순증가다.  이미 단조면 아무것도
    지우지 않으므로 몇 번 불러도 같다.
    """
    out = {}
    for f in [run_dir / "progress.json", *sorted(run_dir.glob("episodes_*.jsonl"))]:
        if not f.is_file():
            continue
        key = "time/total_timesteps" if f.name == "progress.json" else "step"
        rows = []
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rows.append((int(json.loads(line).get(key, 0)), line))
            except ValueError:
                pass
        keep, floor = [], None
        for x, line in reversed(rows):          # 뒤에서부터
            if floor is None or x < floor:
                keep.append(line)
                floor = x
        keep.reverse()
        if len(keep) != len(rows):
            f.write_text("\n".join(keep) + ("\n" if keep else ""), encoding="utf-8")
            out[f.name] = len(rows) - len(keep)
    return out


def _reject_old(path: Path, model, err: Exception | None = None) -> None:
    """지금 구조에 못 싣는 체크포인트면 **소리를 내고 죽는다.**

    2026-09-17 에 LSTM 을 걷어내고 프레임 스태킹 + MLP 로 바꿨다.  그 전에 찍힌
    `last.zip` 은 층 이름도(`lstm_actor.*`) 입력 폭도 다르다.  여기서 조용히
    워밍스타트로 내려가거나 예외를 삼키면, "이어서 학습" 이라고 찍힌 채 아무것도
    이어받지 않은 실행이 몇 시간을 돈다 -- 이 저장소에서 제일 비싼 실수다.
    """
    why = []
    try:
        # `load_data=False` -- zip 의 `data` 에는 cloudpickle 로 굳은 클래스 참조가
        # 들어 있어, 없어진 모듈(`my_network.Tokenizer`)을 물면 진단 자체가 죽는다.
        _d, params, _ = load_from_zip_file(str(path), device="cpu", load_data=False)
        sd = (params or {}).get("policy") or {}
        if any(str(k).startswith(("lstm_actor", "lstm_critic", "lstm.")) for k in sd):
            why.append("LSTM 층이 들어 있다 (2026-09-17 이전 체크포인트)")
        for k, v in sd.items():
            if str(k).endswith("policy_net.0.weight") and hasattr(v, "shape"):
                want = int(model.observation_space.shape[0])
                if int(v.shape[1]) != want:
                    why.append(f"입력 폭이 {int(v.shape[1])} 인데 지금 정책은 {want} 을 받는다")
                break
    except Exception:                                # noqa: BLE001 -- 진단이 실패해도 알린다
        pass
    raise SystemExit(
        f"\n{path} 를 이어받을 수 없다.\n"
        + ("".join(f"  - {w}\n" for w in why) or f"  - {err.__class__.__name__}: {err}\n")
        + "  2026-09-17 에 LSTM 을 걷어내고 프레임 스태킹 + MLP 단일 경로로 바꿨다.\n"
          "  옛 실행은 재개할 수 없다.  `python my_bc.py` 로 BC 를 다시 만든 뒤\n"
          "  `my_train.cmd` (--resume 없이) 로 새로 시작해라.\n")


def restore(model, run_dir: Path) -> int:
    """`run_dir` 의 체크포인트를 `model` 에 싣는다.  돌아온 값은 누적 타임스텝.

    `set_parameters` 는 가중치와 옵티마이저만 싣고 zip 의 `data` 는 읽지 않는다.
    `num_timesteps` 와 `ent_coef` 는 그래서 직접 꺼내 넣는다 -- 안 그러면 이터가
    1 부터 세고, 엔트로피 제어기가 매번 처음 값으로 돌아간다.
    """
    path = run_dir / LAST
    try:
        model.set_parameters(str(path))
    except Exception as e:                           # noqa: BLE001
        _reject_old(path, model, e)
    data, _, _ = load_from_zip_file(str(path), device="cpu")
    steps = int(data.get("num_timesteps", 0))
    model.num_timesteps = steps

    # `ent_coef` 는 이제 상수가 아니라 **제어기의 상태**다 (`my_network._PPO`).
    # 안 이어받으면 밤새 `--retry` 로 되살아나는 실행이 되살아날 때마다 0.003 에서
    # 다시 기어 올라간다 -- 곡선에는 아무 표시도 안 남는다.
    c = data.get("ent_coef")
    if isinstance(c, (int, float)):
        model.ent_coef = float(c)
        print(f"    엔트로피 계수 이어받음 -- ent_coef {float(c):.5f}", flush=True)

    import my_selfplay
    f = run_dir / my_selfplay.SLOTS_F
    if f.is_file():
        my_selfplay.POOL.restore(model, torch.load(f, weights_only=False, map_location="cpu"))
    return steps


def attach(model, run_dir: Path | None) -> None:
    """`my_network.build` 가 물린다.  이후 `tick()` 이 주기적으로 저장한다.

    끝날 때도 저장하게 걸어 둔다 -- 세 갈래 전부.

        정상 종료 / SystemExit     `atexit`
        Ctrl+C, Ctrl+Break        시그널 핸들러
        `my_run.py` 의 멈춤 요청    `.stop` 파일 (`should_stop`)

    남는 구멍은 `taskkill /F` 뿐이고, 그래서 `my_run.py` 는 강제로 죽이기 전에
    먼저 `.stop` 을 놓고 기다린다.
    """
    global _model, _dir, _next_at
    _model, _dir = model, run_dir
    # 🔴 **여기는 이터로 센다.**  `tick()` 이 `iters_of(model)` 과 비교하므로
    # 스텝 수를 넣으면 단위가 섞인다 -- 재개하면 `num_timesteps` 가 수십억이라
    # 체크포인트가 영영 안 찍힌다.  게다가 이 줄은 없는 이름(`EVERY`)을 읽어
    # **`NameError` 로 죽고 있었다** (상수 이름이 `EVERY_IT` 로 바뀔 때 여기만
    # 안 따라왔다).  `build()` 가 항상 부르므로 CPU 경로와 `my_bc.py` 는 시작
    # 즉시 죽는 상태였다 -- GPU 경로는 이 모듈을 안 타서 안 드러났다.
    import my_network                     # 순환 임포트라 `tick()` 처럼 지연한다
    _next_at = my_network.iters_of(model) + EVERY_IT
    STOP_F.unlink(missing_ok=True)          # 지난 실행이 남긴 신호를 치운다
    atexit.register(save)
    for sig in (signal.SIGINT, getattr(signal, "SIGBREAK", None)):
        if sig is None:
            continue
        try:
            signal.signal(sig, _on_signal)
        except (ValueError, OSError):
            pass                            # 메인 스레드가 아니면 걸 수 없다


def _on_signal(signum, frame):
    """Ctrl+C / Ctrl+Break -- 저장하고 끝낸다."""
    save()
    raise SystemExit(130)


#: 이 시각(epoch 초)이 지나면 멈춤 요청과 똑같이 저장하고 끝낸다.  `my_run.py --until HH:MM` 이 건다.
DEADLINE_ENV = "AIRCOMBAT_DEADLINE"


def past_deadline() -> bool:
    raw = os.environ.get(DEADLINE_ENV)
    try:
        return raw is not None and time.time() >= float(raw)
    except ValueError:
        return False


def should_stop() -> bool:
    """`my_run.py` 가 멈추라고 했나(`.stop`), 또는 `--until` 시각이 지났나.  `_PoolBridge` 가 매 스텝 본다."""
    return STOP_F.exists() or past_deadline()


def save() -> None:
    """지금 상태를 체크포인트로 남긴다.  임시 파일에 쓰고 갈아끼운다."""
    if _model is None or _dir is None:
        return
    tmp = _dir / (LAST + ".tmp")
    _model.save(tmp)
    os.replace(tmp, _dir / LAST)

    import my_selfplay
    my_selfplay.POOL.publish(full=True)

    steps = int(getattr(_model, "num_timesteps", 0))
    rollout = int(getattr(_model, "n_steps", 0)) * int(getattr(_model, "n_envs", 0))
    (_dir / NOTE).write_text(json.dumps(dict(
        steps=steps, iter=(steps // rollout if rollout else None),
        pool=[s.tag for s in my_selfplay.POOL.slots],
        elo=round(my_selfplay.POOL._elo, 1),
        at=time.strftime("%Y-%m-%d %H:%M:%S")), ensure_ascii=False, indent=2),
        encoding="utf-8")


def tick() -> None:
    """롤아웃마다 불린다.  `EVERY_IT` 이터가 지났으면 체크포인트를 남긴다."""
    global _next_at
    if _model is None or _dir is None:
        return
    import my_network
    it = my_network.iters_of(_model)
    if it < _next_at:
        return
    _next_at = it + EVERY_IT
    save()
