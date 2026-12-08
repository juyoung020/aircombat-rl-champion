"""JSBSim F-16 GPU 포팅본을 공개 저장소(`jsbsim-f16-cuda`)로 내보낸다.

    python student/gpu/export_sim.py C:\\jsbsim-f16-cuda

**비행 물리 + 대조 도구만** 옮긴다.  학습 코드(리그·관측·보상·PPO)와 오토파일럿은
빼고, 교수님 코드(`aircombat_gym`)의 사본이나 import 가 하나라도 섞이면 실패한다.

옮기면서 하는 일 (식은 한 글자도 안 바꾼다):

  1. `# [export:drop-begin]` ~ `# [export:drop-end]` 블록과 `# [export:drop-line]`
     줄을 뺀다 (학습 환경 전용 조각).
  2. import 경로를 패키지(`jsbsim_f16_cuda`)로 바꾼다.
  3. 모듈 독스트링과 주석을 공개판 글로 바꾼다 (`export_sim_public.py`).  바꿀
     원문이 메인에서 사라졌으면 실패한다.
  4. 금지어 검사 (학습 환경·오토파일럿·개인 경로)와 컴파일 검사.

다시 돌리면 대상의 `jsbsim_f16_cuda/` 만 새로 쓴다.  README·예제·문서·LICENSE 는
대상 저장소 쪽에서 관리한다.  물리를 고친 뒤 이것으로 동기화하고 거기서
`python -m jsbsim_f16_cuda.fdm_verify --check` 로 확인한 다음 커밋한다.
"""
from __future__ import annotations

import ast
import py_compile
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export_sim_public as PUB  # noqa: E402

PKG = PUB.PKG
#: 공개판 모든 .py 머리 (라이선스: f16.xml 이 GPL, JSBSim 이 LGPL-2.1 -> GPL-3.0-or-later).
SPDX = "# SPDX-License-Identifier: GPL-3.0-or-later\n"

#: 물리 본체와 데이터.
CORE = ("f16_core.py", "rbdyn.py", "aero.py", "flcs.py", "propulsion.py",
        "f16_interp.py", "parse_f16.py", "f16_reference.py",
        "f16_tables.npz", "f16_trim.npz",
        # CUDA 융합 커널 -- 공개 코어만.  오토파일럿 커널(fused_fdm)·학습 커널(fused_mlp,
        # fused_obs)은 **절대** 넣지 않는다 (아래 FORBIDDEN 과 _scan 이 한 번 더 막는다).
        "fused_core.py", "nvrtc.py")
#: JSBSim 대조·표 생성 도구.
TOOLS = ("fdm_verify.py", "f16_check.py", "f16_trim_build.py", "validate_aero.py",
         "rbdyn_validate.py")
#: 공개판 안에서 서로 부르는 모듈 이름 (형제 import 를 패키지 import 로 바꾼다).
MODS = tuple(Path(f).stem for f in CORE + TOOLS if f.endswith(".py"))

#: 공개판 어디에도 있으면 안 되는 말.  (이유) -- 학습 환경·오토파일럿·개인 경로가
#: 새지 않게.  CUDA 커널 소스가 들어올 때도 같은 검사를 탄다.
FORBIDDEN = (
    ("aircombat", "교수님 환경/개인 저장소"), ("student", "메인 저장소 경로"),
    ("autopilot", "오토파일럿"), ("Autopilot", "오토파일럿"), ("오토파일럿", "오토파일럿"),
    ("combat_plant", "학습 플랜트"), ("FullDynamics", "학습 플랜트"),
    ("compat_gym", "학습 환경 설정"), ("jsbsim_f16.py", "교수님 백엔드"),
    ("AircraftState", "교수님 백엔드"), ("user one", "개인 경로"), (".venvs", "개인 경로"),
    ("교전", "프로젝트 맥락"), ("학습 환경", "프로젝트 맥락"), ("리그", "프로젝트 맥락"),
    ("e2e_validate", "메인 전용 도구"), ("export:", "남은 드롭 표시"),
    ("에이전트", "작업 이력"), ("담당", "작업 이력"),
    ("fused_fdm", "오토파일럿 커널"), ("fused_mlp", "학습 커널"), ("fused_obs", "학습 커널"),
    ("FusedFDM", "오토파일럿 커널"), ("ap_cmd", "오토파일럿 출력"),
)

_DROP_BEGIN = re.compile(r"^\s*# \[export:drop-begin\]")
_DROP_END = re.compile(r"^\s*# \[export:drop-end\]")
_DROP_LINE = re.compile(r"#\s*\[export:drop-line\]\s*$")


def _drop(text: str, name: str) -> str:
    out, depth = [], 0
    for ln in text.split("\n"):
        if _DROP_BEGIN.match(ln):
            depth += 1
            continue
        if _DROP_END.match(ln):
            if depth == 0:
                raise SystemExit(f"{name}: drop-end 짝이 없다")
            depth -= 1
            continue
        if depth or _DROP_LINE.search(ln):
            continue
        out.append(ln)
    if depth:
        raise SystemExit(f"{name}: drop-begin 이 닫히지 않았다")
    return "\n".join(out)


def _imports(text: str) -> str:
    mod = "|".join(MODS)
    rules = (
        (re.compile(r"\bfrom student\.gpu import\b"), f"from {PKG} import"),
        (re.compile(r"\bfrom student\.gpu\."), f"from {PKG}."),
        (re.compile(rf"^(\s*)import ({mod})\b", re.M), rf"\1from {PKG} import \2"),
        (re.compile(rf"^(\s*)from ({mod}) import\b", re.M), rf"\1from {PKG}.\2 import"),
        # 이 PC 전용 절대경로 (rbdyn_validate).  공개판은 `python -m` 으로 돈다.
        (re.compile(r"^sys\.path\.insert\(0, r\"C:\\aircombat-rl-private[^\n]*\n", re.M), ""),
        (re.compile(r"student/gpu/"), f"{PKG}/"),
        (re.compile(r"python gpu/"), f"python -m {PKG}."),
    )
    for pat, rep in rules:
        text = pat.sub(rep, text)
    return text


def _module_doc(text: str, name: str) -> str:
    new = PUB.MODULE_DOCS.get(name)
    if new is None:
        return text
    tree = ast.parse(text)
    node = tree.body[0]
    if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
        raise SystemExit(f"{name}: 모듈 독스트링이 없다")
    lines = text.split("\n")
    return "\n".join(lines[:node.lineno - 1] + new.split("\n") + lines[node.end_lineno:])


def _edits(text: str, name: str) -> str:
    for fname, old, new in PUB.EDITS:
        if fname != name:
            continue
        n = text.count(old)
        if n != 1:
            raise SystemExit(f"{name}: 공개판 글 교체 원문이 {n} 번 나온다 -- "
                             f"메인 주석이 바뀌었으면 export_sim_public.py 를 고쳐라\n  {old[:120]!r}")
        text = text.replace(old, new)
    return text


def _py(src: Path) -> str:
    text = src.read_text(encoding="utf-8")
    text = _drop(text, src.name)
    text = _module_doc(text, src.name)
    text = _edits(text, src.name)
    return SPDX + _imports(text)


def _scan(root: Path) -> list[str]:
    bad = []
    for f in sorted(root.rglob("*")):
        if f.is_dir() or f.suffix not in (".py", ".md", ".txt", ".toml", ".cu", ".cuh", ".h", ".cpp"):
            continue
        if ".git" in f.parts or f.name == "LICENSE":
            continue
        for i, ln in enumerate(f.read_text(encoding="utf-8").split("\n"), 1):
            for word, why in FORBIDDEN:
                if word in ln:
                    bad.append(f"{f.relative_to(root)}:{i}: '{word}' ({why}): {ln.strip()[:90]}")
        if "autopilot" in f.name.lower():
            bad.append(f"{f.relative_to(root)}: 파일 이름에 autopilot")
    return bad


def main(dst: Path) -> int:
    pkg = dst / PKG
    if pkg.exists():
        shutil.rmtree(pkg)
    pkg.mkdir(parents=True)
    for name in CORE + TOOLS:
        src = HERE / name
        if name.endswith(".py"):
            (pkg / name).write_text(_py(src), encoding="utf-8", newline="\n")
        else:
            shutil.copy2(src, pkg / name)
    (pkg / "__init__.py").write_text(SPDX + PUB.INIT, encoding="utf-8", newline="\n")
    for f in pkg.glob("*.py"):
        py_compile.compile(str(f), doraise=True, cfile=str(pkg / "__pycache__" / (f.stem + ".pyc")))
    shutil.rmtree(pkg / "__pycache__", ignore_errors=True)
    bad = _scan(dst)
    if bad:
        print("공개판에 있으면 안 되는 말이 남았다:\n  " + "\n  ".join(bad[:60]))
        return 1
    print(f"{len(CORE) + len(TOOLS)} 파일 -> {pkg}  (금지어 0, 컴파일 통과)")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(Path(sys.argv[1]).resolve()))
