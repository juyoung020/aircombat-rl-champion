"""학습·대시보드 런처 -- 창 하나를 책임지고 연다.

    python my_run.py                       새로 학습 (CPU 러너 경로)
    python my_run.py --gpu                 새로 학습 (GPU 경로, 실측 93 배)
    python my_run.py --resume              마지막 체크포인트에서 이어서
    python my_run.py --resume s0_2026...   그 실행에서 이어서
    python my_run.py --steps 400000        모르는 인자는 학습 스크립트로 그대로
    python my_run.py --viewer              대시보드 (기본 7800)

밤새 돌릴 때:

    my_train.cmd --gpu --until 07:00 --retry 30

`--until` 은 그 시각에 **이터 경계에서** 저장하고 끝내고, `--retry` 는 에러로 죽으면
마지막 체크포인트에서 다시 띄운다.  둘 다 두 경로에서 똑같이 동작한다.

위 "93 배" 의 근거: GPU 336,000 steps/s (2026-09-18 `runs/g0probe`, 환경 65,472 ·
`n_steps` 96 · 착취자 3 에서 180 초에 14 이터 x 이터당 main 4,321,152 스텝) 대
CPU 3,620 steps/s (`my_env_config.N_RUNNERS` 주석의 러너 28 실측).  CPU 쪽 숫자는
LSTM 을 걷어내기 전에 잰 것이라 지금 CPU 경로는 그보다 빠를 수 있다 -- 배율은 상한이다.

## 두 경로가 이어받는 방식이 다르다 -- 여기서 흡수한다

CPU 경로는 `RESUME` 환경변수를 `my_resume.wanted` 가 읽고, GPU 경로는 `--resume <이름>`
**인자**를 받는다 (`my_resume` 를 안 쓴다).  그래서 `--resume`(이름 없이 = latest)을
GPU 로 넘길 때는 여기서 `runs/latest.txt` 를 읽어 **실제 이름으로 풀어서** 준다.
마감 시각도 같은 이유로 갈린다 -- 환경변수 이름(`AIRCOMBAT_DEADLINE`)은 하나로 맞추고
GPU 쪽은 `train_gpu._past_deadline()` 이 이터 경계에서 본다.

`my_train.cmd` / `my_viewer.cmd` 는 이 파일을 부르는 한 줄짜리 껍데기다.

## 왜 배치가 아니라 파이썬인가

`.cmd` 로 쓰다가 세 번 깨졌다.

- **코드페이지**: cmd 는 배치 파일을 콘솔 ANSI 코드페이지(여기선 949)로 읽는다.
  UTF-8 한글 주석의 바이트가 다시 짝지어지면서 줄이 갈라져, `rem` 줄이 명령으로
  실행됐다.
- **`shift`**: `if (...)` 블록 안의 `%1` 은 블록을 **파싱할 때** 전부 펼쳐지므로
  같은 블록의 `shift` 가 먹지 않는다.  `--steps` 가 실행 이름으로 먹혔다.
- **`taskkill /FI "WINDOWTITLE eq ..."`**: 한글 제목은 매칭하지 못한다.  안 죽은
  채로 학습 둘이 같이 돌아 CPU 를 반씩 나눠 썼다.

여기서는 셋 다 없다.  인자는 `argparse` 로 받고, 로그는 파이썬이 두 갈래로 흘리고,
지난 학습은 **프로세스를 훑어** 끈다 -- 창을 띄운 `cmd.exe` 까지 같이.  PID 파일
하나로는 자식 파이썬만 잡혀 창이 계속 쌓였다.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PID_F = HERE / ".run.pid"           # 직전에 띄운 자식 프로세스
LOG_F = HERE / "train.log"


def _is_ours(tag: str, cmd: str) -> bool:
    """이 커맨드라인이 우리가 띄운 "지난 학습/대시보드" 인가.

    `my_run.py` 만 보고 자르면 학습을 띄울 때 대시보드까지 죽는다 -- 둘 다
    같은 런처를 쓰기 때문이다.  그래서 `--viewer` 로 갈라 본다.
    """
    viewer = "--viewer" in cmd
    if tag == "viewer":
        return viewer or "server.py" in cmd or "my_viewer.cmd" in cmd
    if viewer:
        return False
    return any(m in cmd for m in ("my_run.py", "train.py", "spawn_main",
                                  "my_train.cmd", "train_gpu.py"))


def _procs() -> list[tuple[int, int, str]]:
    """(pid, 부모 pid, 커맨드라인) 목록.  못 읽으면 빈 목록."""
    ps = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe' or "
          "Name='cmd.exe'\" | ForEach-Object "
          "{ \"$($_.ProcessId)`t$($_.ParentProcessId)`t$($_.CommandLine)\" }")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                             capture_output=True, text=True, timeout=30,
                             encoding="utf-8", errors="replace").stdout
    except (OSError, subprocess.SubprocessError):
        return []
    got = []
    for line in out.splitlines():
        bits = line.split("	")
        if len(bits) >= 3 and bits[0].strip().isdigit():
            got.append((int(bits[0]), int(bits[1] or 0), bits[2]))
    return got


STOP_F = HERE / ".stop"
STOP_WAIT_S = 40.0          # 스스로 저장하고 끝날 때까지 기다리는 시간


def _ask_stop(tag: str) -> None:
    """강제로 죽이기 **전에** 스스로 저장하고 끝내라고 한다.

    `taskkill /F` 로는 저장할 틈이 없어 체크포인트가 늘 뒤처졌고, 그 뒤처진
    만큼을 다음 재개가 잘라내야 했다.  `.stop` 을 놓으면 학습이 롤아웃 경계에서
    보고 체크포인트를 남긴 뒤 끝난다 -- 잘라낼 것이 안 생긴다.

    끝까지 안 끝나면(코드가 옛것이거나 멎었으면) 부르는 쪽이 강제로 죽인다.
    """
    if tag != "train":
        return
    alive = [pid for pid, _p, cmd in _procs()
             if pid not in _mine() and cmd and _is_ours(tag, cmd)]
    if not alive:
        return
    STOP_F.write_text("stop", encoding="utf-8")
    print(f"    지난 학습에 멈춤 요청 -- 체크포인트를 남기는 중 "
          f"(최대 {STOP_WAIT_S:.0f}초)", flush=True)
    end = time.time() + STOP_WAIT_S
    while time.time() < end:
        time.sleep(1.0)
        if not any(pid for pid, _p, cmd in _procs()
                   if pid not in _mine() and cmd and _is_ours(tag, cmd)):
            print("    지난 학습이 스스로 끝났다", flush=True)
            break
    STOP_F.unlink(missing_ok=True)


def _mine() -> set[int]:
    """나와 내 조상들.  여기에 손대면 방금 띄운 학습이 같이 죽는다."""
    rows = _procs()
    parent = {pid: ppid for pid, ppid, _ in rows}
    out, cur = set(), os.getpid()
    for _ in range(8):
        out.add(cur)
        cur = parent.get(cur, 0)
        if not cur:
            break
    return out


def _kill_previous(tag: str) -> None:
    """지난 학습(또는 대시보드)을 **창까지** 끈다.

    먼저 `_ask_stop` 으로 스스로 끝낼 기회를 준다.  그래도 남아 있으면 프로세스를
    훑어 우리 표식(`_is_ours`)이 있는 것을 전부 끈다.

    PID 파일 하나로는 모자랐다 -- 그것은 자식 파이썬만 가리키고, 그 창을 띄운
    `cmd.exe` 와 이전 런처 자신은 남는다.  그래서 창이 계속 쌓였다.

    나와 내 조상은 건드리지 않는다 -- 지금 이 창을 닫으면 방금 띄운 학습도 같이
    죽는다.  `/T` 라 자식(subproc 러너)까지 같이 간다.
    """
    _ask_stop(tag)
    me = os.getpid()
    rows = _procs()
    parent = {pid: ppid for pid, ppid, _ in rows}
    mine = set()                       # 나와 내 조상들
    cur = me
    for _ in range(8):
        mine.add(cur)
        cur = parent.get(cur, 0)
        if not cur:
            break
    for pid, _ppid, cmd in rows:
        if pid in mine or not cmd:
            continue
        if _is_ours(tag, cmd):
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    PID_F.with_name(f".{tag}.pid").unlink(missing_ok=True)


def _run(cmd: list[str], tag: str, log: Path | None, append: bool = False) -> int:
    """자식을 띄우고 출력을 화면과 로그로 동시에 흘린다.

    `-u` 로 띄우므로 줄이 바로 온다.  로그가 있어야 창이 닫힌 뒤에도
    진행 줄(최근 판 승률, Elo)을 볼 수 있다.  재시작(`--retry`)은 이어 쓴다.
    """
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    p = subprocess.Popen(cmd, cwd=str(HERE), env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace",
                         bufsize=1)
    PID_F.with_name(f".{tag}.pid").write_text(str(p.pid), encoding="utf-8")
    out = log.open("a" if append else "w", encoding="utf-8") if log else None
    try:
        for line in p.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if out:
                out.write(line)
                out.flush()
        return p.wait()
    except KeyboardInterrupt:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return 130
    finally:
        if out:
            out.close()
        f = PID_F.with_name(f".{tag}.pid")
        try:                       # 내가 쓴 것일 때만 지운다 (다음 런처의 것을 지우지 않게)
            if f.read_text(encoding="utf-8").strip() == str(p.pid):
                f.unlink()
        except OSError:
            pass


def _need_gpu() -> None:
    """GPU 경로를 띄우기 전에 **이 파이썬이 그것을 돌릴 수 있는지** 확인한다.

    🔴 여기서 안 막으면 **조용히 죽는다.**  실제로 밟았다: `my_train.cmd` 가 맨
    `python` 을 쓰는데 이 PC 에서는 그것이 PATH 상의 **torch 없는 시스템 파이썬**
    이었다.  창은 멀쩡히 뜨고, 제목도 붙고, 아무 일도 안 일어난다.  로그는 지난
    실행의 내용이 그대로 남아 있어서 **성공한 것처럼 보이기까지 한다.**

    자식이 아니라 **이 프로세스**에서 검사한다 -- `_run` 이 `sys.executable` 로
    자식을 띄우므로 여기서 되면 자식도 된다.
    """
    venv = r"%USERPROFILE%\.venvs\aircombat-cu\Scripts\python.exe"
    try:
        import torch
    except ImportError:
        raise SystemExit(
            "\n  이 파이썬에 torch 가 없다 -- GPU 학습을 띄울 수 없다.\n"
            f"    지금:  {sys.executable}\n"
            f"    필요:  {venv}\n"
            "  `my_train.cmd` 가 venv 를 먼저 찾게 되어 있다.  그것으로 띄워라.\n")
    if not torch.cuda.is_available():
        raise SystemExit(
            f"\n  torch 는 있는데 CUDA 를 못 쓴다 (torch {torch.__version__}).\n"
            "  드라이버나 빌드를 확인해라 -- CPU 로 떨어뜨리지 않는다.  환경 65,472 은\n"
            "  CPU 에서 사실상 안 끝나고, 그것이 '느린 학습' 으로 보이면 더 나쁘다.\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--resume", nargs="?", const="latest", default=None,
                    metavar="RUN",
                    help="이어서 학습.  실행 이름을 주지 않으면 마지막 체크포인트")
    ap.add_argument("--viewer", action="store_true", help="대시보드를 연다")
    ap.add_argument("--port", type=int, default=7800, help="대시보드 포트")
    ap.add_argument("--host", default="127.0.0.1",
                    help="대시보드 주소.  0.0.0.0 이면 같은 망(Tailscale 포함)의 폰에서도 열린다")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--retry", type=int, default=0, metavar="N",
                    help="학습이 에러로 죽으면 마지막 체크포인트에서 N 번까지 다시 띄운다")
    ap.add_argument("--until", default=None, metavar="HH:MM",
                    help="그 시각(오늘, 지났으면 내일)에 체크포인트를 남기고 끝낸다.  "
                         "--steps 가 없으면 스텝 수는 사실상 무제한")
    ap.add_argument("--gpu", action="store_true",
                    help="GPU 경로(gpu/train_gpu.py)로 학습한다.  창·이어받기·재시작·"
                         "마감시각이 CPU 경로와 똑같이 동작한다")
    args, rest = ap.parse_known_args(argv)      # 모르는 인자는 학습 스크립트로 넘긴다
    if args.until and not args.viewer:
        import datetime as _dt
        hh, mm = (int(x) for x in args.until.split(":"))
        now = _dt.datetime.now()
        when = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if when <= now:
            when += _dt.timedelta(days=1)
        os.environ["AIRCOMBAT_DEADLINE"] = str(when.timestamp())   # `my_resume.DEADLINE_ENV`
        print(f"{when:%Y-%m-%d %H:%M} 에 저장하고 끝낸다", flush=True)
        if _steps_of(rest) is None:
            rest = [*rest, "--steps", str(10 ** 10)]

    if args.viewer:
        _kill_previous("viewer")
        print(f"대시보드  http://{args.host}:{args.port}/", flush=True)
        return _run([sys.executable, "-u", "viewer/server.py",
                     "--host", args.host, "--port", str(args.port)], "viewer", None)

    # 🔴 **죽이기 전에 검사한다.**  순서가 반대면 띄우지도 못할 실행이 돌고 있던
    # 학습을 죽이고 끝난다 -- 실제로 한 번 날렸다.  검사는 공짜지만 되돌리기는 비싸다.
    if args.gpu:
        _need_gpu()

    _kill_previous("train")
    start = 0
    name = None
    if args.resume:
        os.environ["RESUME"] = args.resume      # `my_resume.wanted` 가 읽는다 (CPU 경로)
        print(f"이어서 학습  RESUME={args.resume}", flush=True)
        name = _latest_run() if args.resume in ("latest", "1", "true", "last") else args.resume
        start = _checkpoint_steps(name) if name else 0

    if args.gpu:
        # GPU 경로는 이어받을 실행을 **환경변수가 아니라 인자로** 받는다
        # (`my_resume` 를 안 쓴다 -- 그쪽은 CPU 러너 경로 전용이다).  그래서
        # "latest" 를 여기서 실제 이름으로 풀어서 넘긴다.  풀 이름이 없으면
        # (첫 학습이라 `latest.txt` 가 없으면) 그냥 새로 시작한다.
        rest = [*rest, *(["--resume", name] if name else [])]
        cmd = [sys.executable, "-u", "gpu/train_gpu.py", "--seed", str(args.seed), *rest]
    else:
        cmd = [sys.executable, "-u", "train.py", "--seed", str(args.seed), *rest]
    print(f"$ {' '.join(cmd[1:])}", flush=True)
    code = _run(cmd, "train", LOG_F)
    return _retry(code, args, rest, start)


RUNS_D = HERE / "runs"
RETRY_WAIT_S = 15.0


def _latest_run() -> str | None:
    try:
        return (RUNS_D / "latest.txt").read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def _checkpoint_steps(name: str) -> int:
    """그 실행의 마지막 체크포인트 스텝.  없으면 0.  (`my_resume.steps_in` 과 같은 파일)"""
    import json
    try:
        return int(json.loads((RUNS_D / name / "last.json").read_text(encoding="utf-8"))["steps"])
    except (OSError, ValueError, KeyError):
        return 0


def _steps_of(rest: list[str]) -> int | None:
    for i, a in enumerate(rest):
        if a == "--steps" and i + 1 < len(rest):
            return int(rest[i + 1])
        if a.startswith("--steps="):
            return int(a.split("=", 1)[1])
    return None


def _with_steps(rest: list[str], steps: int) -> list[str]:
    out, skip = [], False
    for i, a in enumerate(rest):
        if skip:
            skip = False
            continue
        if a == "--steps":
            skip = True
            continue
        if a.startswith("--steps="):
            continue
        out.append(a)
    return [*out, "--steps", str(steps)]


def _retry(code: int, args, rest: list[str], start: int) -> int:
    """에러로 끝났으면 마지막 체크포인트에서 이어 띄운다 -- 밤새 돌리는 학습용.

    다시 띄우지 않는 경우:
      0    끝까지 돌았거나 `.stop` 멈춤 요청으로 저장하고 끝났다
      130  Ctrl+C
      창을 닫음 -- 이 런처 자신이 같이 죽는다

    목표 총량은 처음 띄울 때의 `start + --steps` 로 고정하고, 다시 띄울 때는 **남은 스텝만**
    넘긴다.  `train.py` 는 이어받은 스텝 위에 `--steps` 만큼 더 도므로, 같은 값을 다시 주면
    재시작할 때마다 목표가 늘어난다.  체크포인트가 아직 없으면 새 실행으로 처음부터 띄운다.
    """
    steps = _steps_of(rest)
    if steps is None:
        run = _latest_run()
        try:
            import json
            steps = int(json.loads((RUNS_D / run / "run.json").read_text(encoding="utf-8"))["total_steps"])
        except (OSError, ValueError, KeyError, TypeError):
            steps = 0
    target = start + steps
    tries = 0
    while code not in (0, 130) and tries < args.retry:
        deadline = os.environ.get("AIRCOMBAT_DEADLINE")
        if deadline and time.time() >= float(deadline):
            print("\n    --until 시각이 지났다 -- 다시 띄우지 않는다", flush=True)
            break
        tries += 1
        run = _latest_run()
        done = _checkpoint_steps(run) if run else 0
        left = target - done
        if left <= 0:
            print(f"\n    목표 {target:,} 스텝에 이미 닿았다 -- 다시 띄우지 않는다", flush=True)
            break
        print(f"\n    학습이 코드 {code} 로 끝났다 -- {RETRY_WAIT_S:.0f}초 뒤 다시 띄운다 "
              f"({tries}/{args.retry}, {run} @ {done:,}, 남은 {left:,})", flush=True)
        time.sleep(RETRY_WAIT_S)
        if done > 0:
            os.environ["RESUME"] = run
        else:
            os.environ.pop("RESUME", None)
        more = _with_steps(rest, left)
        if args.gpu:
            # GPU 경로는 이어받을 실행을 인자로 받는다 (환경변수를 안 본다).
            more = [*more, *(["--resume", run] if done > 0 else [])]
            script = "gpu/train_gpu.py"
        else:
            script = "train.py"
        cmd = [sys.executable, "-u", script, "--seed", str(args.seed), *more]
        print(f"$ RESUME={os.environ.get('RESUME', '')} {' '.join(cmd[1:])}", flush=True)
        code = _run(cmd, "train", LOG_F, append=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
