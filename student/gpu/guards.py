"""조용히 틀리는 자리를 잡는 검사.

    python student/gpu/guards.py

**이 파일이 막는 고장은 전부 "돌아가는데 답만 다른" 종류다.**  GPU 포팅은 계층마다
수치 대조가 붙어 있어서 값이 틀리면 대개 걸린다.  그런데 아래 넷은 대조를 통과한
뒤에 **나중에** 생긴다 -- 누가 모듈에 상태를 하나 더 넣거나, 표를 한쪽만 고치거나,
에피소드 도중에 계약을 다시 심거나 할 때다.  그때 터지는 것이 아니라 **조용히**
값이 어긋나므로, 사람이 아니라 검사가 잡아야 한다.

    1. 상태 등록 누락      그래프 모드에서만 옛 값을 계속 읽는다
    2. 질량표 이중 관리    한쪽만 고치면 배선과 검증이 다른 기체를 난다
    3. 계약의 각속도 부재  에피소드 도중 계약을 심으면 pqr 이 0 으로 지워진다
    4. 재대입 회귀         `self.x = ...` 하나가 그래프 캡처를 무력화한다
    5. 리그 보상 기준선    exploiter 가 Main 과 다른 목적함수를 풀면 뜻이 없다
    6. 기록 이동성        절대 경로가 박히면 폴더를 옮기는 순간 이어받기가 죽는다
    7. 이터 단조성        이터가 리셋되면 스냅샷·리그 사이클 시계가 같이 리셋된다
    8. NaN 안전 인덱싱    clamp 는 NaN 을 통과시킨다 -- 캐스트가 그것을 INT64_MIN 으로
    9. 판정 코드 일치      보상이 엔진과 다른 순서로 읽으면 동시격추·시간초과 보상이 뒤바뀐다
   10. 배치 파일 ASCII     cmd 는 코드페이지로 읽는다 -- 한글 주석 한 줄이 명령으로 실행된다
   11. 조종간 플랜트       F16Stick 은 FullDynamics 의 사본이다 -- 한쪽만 고치면 갈라진다
   12. 융합 커널 정합      물리 식을 torch 쪽만 고치면 학습(커널)과 검증(torch)이 다른 기체를 난다

CI 가 없으므로 **배선이나 물리 계층을 고친 뒤에는 이것을 돌려라.**
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import torch


def _tensor_attrs(obj, skip=()) -> dict:
    """인스턴스가 들고 있는 (B,...) 텐서 속성.  버퍼·상수는 이름으로 거른다."""
    out = {}
    for name, val in vars(obj).items():
        if name in skip or not torch.is_tensor(val):
            continue
        if val.numel() == 0 or val.dim() == 0:
            continue
        out[name] = val
    return out


def check_state_registry(n: int = 8, device: str = "cpu") -> list[str]:
    """[1] 배선의 상태 목록이 모듈이 실제로 들고 있는 상태를 전부 덮는가.

    `combat_plant` 가 CUDA 그래프를 쓰려고 지속 상태를 고정 버퍼에 묶는데, 그 목록
    (`_RB_STATE`/`_AP_STATE`/`_TG_STATE`/`BatchFLCS.N_STATE_KEYS`)은 **손으로 적은
    것**이다.  물리 담당이 모듈에 상태를 하나 더 넣고 이 목록에 안 적으면, 그 상태만
    캡처 시점 값에 얼어붙어 **그래프 모드에서만** 틀린다.  eager 로 검증하면 통과한다.
    """
    import combat_plant as P
    from flcs import BatchFLCS

    bad = []
    plant = P.FullDynamics(n=n, device=device)
    registries = {
        "rb": (plant.rb, set(P.FullDynamics._RB_STATE)),
        "ap": (plant.ap, set(P.FullDynamics._AP_STATE)),
        "tg": (plant.tg, set(P.FullDynamics._TG_STATE)),
        "flcs": (plant.flcs, set(BatchFLCS.N_STATE_KEYS)),
    }
    # 한 스텝 돌려 상태가 실제로 갱신되는지 본 뒤 비교한다 -- 생성자만으로는
    # 지연 생성되는 상태를 못 본다.
    before = {k: {a: t.clone() for a, t in _tensor_attrs(o).items()}
              for k, (o, _) in registries.items()}
    z = torch.zeros(n, 2, device=device)          # 기체 단위 델타 (판 n x 기체 2)
    S = torch.zeros(n, 2, 9, device=device)
    plant.step(S, z, z, z)
    for key, (obj, listed) in registries.items():
        live = _tensor_attrs(obj)
        # 목록에 오른 텐서가 실제로 덮는 **저장소**를 모은다.  포장(packed) 텐서 하나를
        # 이름별 뷰로 쪼개 쓰는 모듈이 있어서(FLCS 의 `_state` 가 18 개 뷰의 원본이다),
        # 이름만 대조하면 그 원본이 "등록 안 된 상태" 로 잘못 걸린다.  같은 저장소면
        # 고정 버퍼에 이미 묶여 있는 것이므로 덮인 것이 맞다.
        covered = {live[a].untyped_storage().data_ptr() for a in listed if a in live}
        moved = {a for a, t in live.items()
                 if a in before[key] and not torch.equal(t, before[key][a])}
        missing = sorted(a for a in moved - listed
                         if live[a].untyped_storage().data_ptr() not in covered)
        if missing:
            bad.append(f"[1] {key}: 스텝마다 바뀌는데 목록에도 없고 다른 등록 텐서와 "
                       f"저장소도 공유하지 않는다 -> {missing}")
    return bad


def check_mass_table() -> list[str]:
    """[2] 질량 램프 표가 두 곳에 복사돼 있다 -- 값이 갈라지지 않았는가.

    배선(`combat_plant.MassModel`)이 검증(`e2e_validate.MassModel`)에서 표를 **복사**
    해 갔다.  일부러 그랬다 -- 검증이 배선에서 값을 가져오면 자기 자신을 검증하는 꼴이
    된다.  대신 **둘이 갈라지는 것**을 여기서 잡는다.  한쪽만 고치면 배선과 검증이
    다른 기체를 날게 된다.
    """
    import combat_plant as P
    import e2e_validate as E

    bad = []
    a, b = P.MassModel, E.MassModel
    for name in ("REFUEL_PPS", "FUEL_CAP_LBS", "FUEL0_LBS", "EMPTY_LBS"):
        va, vb = getattr(a, name, None), getattr(b, name, None)
        if va is None or vb is None:
            bad.append(f"[2] MassModel.{name} 이 한쪽에만 있다 (배선 {va!r} / 검증 {vb!r})")
        elif abs(float(va) - float(vb)) > 1e-9:
            bad.append(f"[2] MassModel.{name} 불일치: 배선 {va} / 검증 {vb}")
    for name in ("_F", "_TAB"):
        va, vb = getattr(a, name, None), getattr(b, name, None)
        if va is None or vb is None:
            continue
        ta, tb = torch.as_tensor(va, dtype=torch.float64), torch.as_tensor(vb, dtype=torch.float64)
        if ta.shape != tb.shape or not torch.allclose(ta, tb, atol=1e-9):
            bad.append(f"[2] MassModel.{name} 표가 갈라졌다 (최대차 "
                       f"{(ta - tb).abs().max().item() if ta.shape == tb.shape else 'shape'})")
    return bad


def check_contract_pqr(device: str = "cpu") -> list[str]:
    """[3] 계약 9 개에 각속도가 없다 -- 에피소드 도중에 심으면 pqr 이 지워진다.

    계약 `(B,2,9)` 는 **실제 교전 서버가 주는 값**과 같아서 각속도가 없다.  그래서
    `set_from_contract`/`reset_masked` 는 pqr 을 0 으로 놓는다 (새 판 전제).  이것을
    에피소드 **도중에** 부르면 기체가 돌던 것이 조용히 멎는다.  여기서는 그 성질이
    실제로 그런지 확인만 한다 -- 부르는 쪽이 조심해야 한다는 근거를 남기려는 것이다.
    """
    import rbdyn as R

    bad = []
    body = R.RigidBody6DOF(batch_shape=(4,), device=device)
    s = torch.zeros(4, 9, device=device)
    s[:, 2] = 6096.0            # 20,000 ft
    s[:, 7] = 200.0             # 북쪽으로 200 m/s
    body.set_from_contract(s)
    body.pqr.fill_(0.5)         # 돌고 있는 상태를 흉내낸다
    body.set_from_contract(s)   # 에피소드 도중에 다시 심으면?
    if float(body.pqr.abs().max()) != 0.0:
        bad.append("[3] set_from_contract 가 pqr 을 지우지 않는다 -- 이 검사의 전제가 바뀌었다")
    return bad


def check_no_reassign(frames: int = 6, device: str = "cpu") -> list[str]:
    """[4] 지속 상태가 제자리로 갱신되는가 (`data_ptr` 불변).

    `self.x = torch.where(...)` 로 **재대입**하면 캡처된 커널이 캡처 당시 주소를 계속
    읽어 **그래프 모드에서만** 틀린다.  값 대조로는 안 잡히고 주소로만 잡힌다.
    """
    import combat_plant as P

    bad = []
    plant = P.FullDynamics(n=8, device=device)
    z = torch.zeros(8, 2, device=device)
    S = torch.zeros(8, 2, 9, device=device)
    plant.step(S, z, z, z)
    watched = {}
    for tag, obj in (("rb", plant.rb), ("ap", plant.ap), ("tg", plant.tg), ("flcs", plant.flcs)):
        for name, t in _tensor_attrs(obj).items():
            watched[f"{tag}.{name}"] = t.data_ptr()
    for _ in range(frames):
        plant.step(S, z, z, z)
    for tag, obj in (("rb", plant.rb), ("ap", plant.ap), ("tg", plant.tg), ("flcs", plant.flcs)):
        for name, t in _tensor_attrs(obj).items():
            key = f"{tag}.{name}"
            if key in watched and t.data_ptr() != watched[key]:
                bad.append(f"[4] {key} 가 재대입됐다 (주소 변경) -- 그래프 캡처가 무력해진다")
    return bad


def check_reward_weights() -> list[str]:
    """[5] 리그의 보상 기준선이 `my_reward.yaml` 과 같은가.

    `league.BASE` 는 exploiter 성향표의 기준선이자 `balanced` 자신이다.  전에는 여기에
    **손으로 베낀 사본**이 있었고, `lift` 항이 새로 들어갔을 때 이쪽만 안 따라와서
    exploiter 넷이 전부 `lift=0` 으로 돌 뻔했다.

    **왜 그것이 나쁜가**: Main 과 목적함수가 다른 exploiter 는 "Main 의 약점" 이 아니라
    **다른 게임**을 푸는 것이다.  거기서 찾은 약점은 Main 에게 뜻이 없고, 그런데도
    리그는 그것을 풀에 넣어 Main 을 그쪽으로 끌고 간다.  **곡선에는 안 보인다.**

    지금은 `league._base()` 가 yaml 을 읽으므로 갈라질 수 없다.  이 검사는 누군가
    다시 사본으로 되돌리는 것을 막는다.
    """
    import league as L
    import reward_t as R
    bad = []
    want, got = R.load_weights(), dict(L.BASE)
    miss = sorted(set(want) - set(got))
    extra = sorted(set(got) - set(want))
    diff = sorted(k for k in set(want) & set(got)
                  if abs(float(want[k]) - float(got[k])) > 1e-12)
    if miss:
        bad.append(f"[5] `league.BASE` 에 없는 항: {miss}  "
                   f"-- exploiter 가 그 항을 0 으로 보고 돈다")
    if extra:
        bad.append(f"[5] `my_reward.yaml` 에 없는 항이 `league.BASE` 에 있다: {extra}")
    if diff:
        bad.append(f"[5] 값이 다른 항: "
                   + ", ".join(f"{k} {want[k]} vs {got[k]}" for k in diff))
    if not bad:
        print(f"[5] 보상 기준선  항 {len(want)} 개 일치 "
              f"(`league.BASE` <- `my_reward.yaml`)")
    return bad


def check_run_dir_portable() -> list[str]:
    """[6] 실행 기록이 **옮길 수 있는가** -- 절대 경로가 박혀 있지 않은가.

    리그는 구성원 가중치 파일의 경로를 `league.json` 에 적는다.  전에는 **절대 경로**
    였고, 그래서 실행 폴더를 옮기거나 **이름만 바꿔도** 다음 시작이 `FileNotFoundError`
    로 죽었다.  실제로 밟았다 -- 이어받을 체크포인트를 고르려고 폴더 이름을 바꿨더니
    학습이 안 떴다.

    **기록은 옮길 수 있어야 한다.**  다른 기계로 복사하거나, 이름을 바꿔 보관하거나,
    폴더를 통째로 백업하는 것이 전부 이 성질에 기댄다.

    검사는 `student/runs/` 의 모든 `league.json` 을 훑어 `path` 가 절대 경로인 것을
    찾는다.  옛 기록은 `actor_sd` 가 절대 경로도 받아 주므로 **경고만** 한다 --
    지금 쓰는 코드가 절대 경로를 **새로 적지 않는 것**이 핵심이다.
    """
    import json
    bad = []
    runs = Path(__file__).resolve().parents[1] / "runs"
    n_abs = n_rel = 0
    for f in sorted(runs.glob("*/league.json")) if runs.exists() else []:
        try:
            got = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for m in got.get("members") or []:
            q = m.get("path") or ""
            if not q:
                continue
            if Path(q).is_absolute():
                n_abs += 1
            else:
                n_rel += 1
    # 새로 적는 코드가 상대 경로를 쓰는지 -- 소스를 직접 본다 (기록이 없어도 잡힌다)
    src = (Path(__file__).resolve().parent / "league.py").read_text(encoding="utf-8")
    if 'path = str(d / f"{mid:04d}' in src:
        bad.append("[6] `league.add_member` 가 **절대 경로**를 적는다 -- 실행 폴더를 "
                   "옮기거나 이름을 바꾸면 다음 시작이 FileNotFoundError 로 죽는다")
    if not bad:
        note = f"  (옛 절대 경로 {n_abs} 개는 읽기만 지원)" if n_abs else ""
        print(f"[6] 기록 이동성  상대 경로 {n_rel} 개{note}")
    return bad


def check_iter_monotonic() -> list[str]:
    """[7] 기록의 이터 번호가 **뒤로 안 가는가**.

    🔴 이어받을 때 `it` 이 0 부터 다시 세는 버그가 있었다.  한 실행에서 이터가
    225 -> 1, 31 -> 1, 19 -> 1 로 세 번 되돌아갔다.

    **왜 치명적인가 -- 간격이 전부 `it % N == 0` 꼴이다.**  이터가 리셋되면
    스냅샷 간격(`league.SNAPSHOT_EVERY_IT` 25 가 하한이고 실제 간격은
    `snapshot_every(판 길이)` -- 기본 설정에서 63)·`CYCLE_ITERS`(500)·
    `SAVE_EVERY_IT`(10) 시계가 같이 리셋된다.
    63 이터 전에 끊기기를 반복하면 **스냅샷이 영영 안 찍히고**, 리그 사이클이 한 번도
    안 돌아 Nash 후보 편입이 멈춘다.  실제로 구성원이 3 명에서 안 늘고 `nash`/`cand`
    좌석이 영원히 비어 있었다.

    **승률 곡선에는 아무것도 안 보인다.**  그냥 "리그가 잘 안 붙네" 로 읽힌다.

    옛 기록에는 그 자국이 남아 있으므로 **경고만** 하고, 지금 코드가 되돌리지 않는지를
    소스로 확인한다 (`_resume_it` 이 `max(last.json, progress.json 줄 수)` 를 쓴다).
    """
    import json
    bad = []
    runs = Path(__file__).resolve().parents[1] / "runs"
    old = []
    for f in sorted(runs.glob("*/progress.json")) if runs.exists() else []:
        prev, drops = -1, 0
        try:
            with f.open(encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        it = int(json.loads(line).get("time/iterations", 0))
                    except (json.JSONDecodeError, TypeError, ValueError):
                        continue
                    if it <= prev:
                        drops += 1
                    prev = it
        except OSError:
            continue
        if drops:
            old.append(f"{f.parent.name} {drops} 회")

    src = (Path(__file__).resolve().parent / "train_gpu.py").read_text(encoding="utf-8")
    if "start_it = _resume_it(" not in src:
        bad.append("[7] 재개가 `_resume_it` 을 안 쓴다 -- 이터가 0 부터 다시 세면 "
                   "스냅샷·리그 사이클 시계가 통째로 리셋된다")
    if "it = start_it" not in src:
        bad.append("[7] 학습 루프가 `it = start_it` 로 시작하지 않는다")

    if not bad:
        note = f"  (옛 기록에 되돌아간 자국: {', '.join(old)})" if old else ""
        print(f"[7] 이터 단조성  재개가 `_resume_it` 을 쓴다{note}")
    return bad


def check_nan_safe_index() -> list[str]:
    """[8] 표를 찾는 함수에 **NaN 을 넣어도 안 죽는가**.

    🔴 2026-09-17 이터 225 와 2026-09-18 이터 4,570 의 CUDA 크래시가 이것이었다:

        IndexKernel.cu:111  Assertion `-sizes[i] <= index && index < sizes[i]`

    **`torch.clamp` 는 NaN 을 통과시킨다.**  `autopilot.NMaxTable` 이 실수 공간에서
    clamp 한 뒤 `.long()` 으로 캐스트했는데, 그 캐스트가 NaN 을 **`INT64_MIN`** 으로
    만들어 6x10 표를 벗어났다.  `--retry` 가 자동 재개로 **두 번 다 가려 줬다.**

    **왜 앞선 검사 일곱이 못 잡았나** -- 전부 배선·구조 점검이고
    **수치 검사가 0 개, 인덱스 범위 검사가 0 개**였다.  커널이 잡는 그 계약을 파이썬
    쪽에서 아무도 안 봤다.

    여기서는 표를 찾는 함수마다 `nan`·`inf`·거대값을 **실제로 넣어 부른다.**
    죽지 않고 결과가 표 범위 안이면 통과다 (NaN 결과는 허용한다 -- 깨진 상태를
    멀쩡한 값으로 둔갑시키는 것이 더 나쁘다).
    """
    import torch
    bad = []
    nan, inf = float("nan"), float("inf")
    probes = [nan, inf, -inf, 1e30, -1e30, 0.0]

    def _call(name, fn_, *cols):
        try:
            out = fn_(*cols)
        except Exception as e:                      # noqa: BLE001
            bad.append(f"[8] {name} 가 극단 입력에 터진다: {type(e).__name__} {e}")
            return None
        return out

    # --- autopilot.NMaxTable --------------------------------------------
    import autopilot as _ap
    t = _ap.NMaxTable("cpu", torch.float64)
    v = torch.tensor(probes, dtype=torch.float64)
    h = torch.tensor(probes[::-1], dtype=torch.float64)
    out = _call("autopilot.NMaxTable", t, v, h)
    nan_seen = 0
    if out is not None:
        # 🔴 **계수기가 살아 있는지도 여기서 본다** (2026-09-18).  전에는 아래
        # 출력이 `getattr(NMaxTable, "nan_seen", 0)` 을 읽었는데 그런 속성이
        # 없어 **늘 0** 이었다 -- "NaN 입력 0 건 감지" 가 계약 위반이 아니라
        # 오탈자였다.  실제 계수기(`nan_count`)를 읽고, 방금 넣은 NaN/inf 를
        # 못 셌으면 **배선이 끊긴 것**이므로 실패로 친다.
        # 세는 것은 **NaN 뿐**이다.  `inf` 는 앞의 `clamp` 가 표 끝 칸으로 제대로
        # 보내므로 깨진 상태가 아니다 (그 거동을 바꾸면 안 된다 -- `__call__` 주석).
        n_bad_in = int((torch.isnan(v) | torch.isnan(h)).sum())
        nan_seen = t.nan_count(reset=True)
        if nan_seen != n_bad_in:
            bad.append(f"[8] NMaxTable.nan_count 가 안 센다: NaN 입력 "
                       f"{n_bad_in} 건인데 {nan_seen} 으로 찍힌다 -- 플랜트 안의 "
                       f"NaN 을 볼 눈이 이것뿐이다 (`vec.take_nan_count`)")
        fin = out[torch.isfinite(out)]
        lo, hi = float(_ap.N_STRUCT), 0.0
        tab = torch.tensor(_ap._N_MAX_TABLE, dtype=torch.float64)
        lo, hi = float(tab.min()), min(float(tab.max()), float(_ap.N_STRUCT))
        if fin.numel() and (float(fin.min()) < lo - 1e-9
                            or float(fin.max()) > hi + 1e-9):
            bad.append(f"[8] NMaxTable 결과가 표 범위 [{lo}, {hi}] 를 벗어났다: "
                       f"[{float(fin.min())}, {float(fin.max())}]")

    # --- 소스 검사: 실수 clamp 뒤 캐스트하는 자리가 또 생겼나 -------------
    # 형제 자리들은 전부 **정수를 만든 뒤** clamp 한다 (searchsorted/bucketize).
    # 순서가 반대인 것이 이 버그의 본체이므로 그 무늬를 소스에서 막는다.
    here = Path(__file__).resolve().parent
    for f in sorted(here.glob("*.py")):
        if f.name == "guards.py":
            continue
        src = f.read_text(encoding="utf-8")
        for n, line in enumerate(src.splitlines(), 1):
            t_ = line.strip()
            # `....clamp(...).long()` / `.clamp(...).int()` -- 실수 clamp 뒤 캐스트
            if ".clamp(" in t_ and (").long()" in t_ or ").int()" in t_):
                if t_.index(".clamp(") < t_.rindex(").long()" if ").long()" in t_
                                                   else ").int()"):
                    bad.append(f"[8] {f.name}:{n} 이 **실수 clamp 뒤 캐스트**한다 -- "
                               f"clamp 는 NaN 을 통과시키고 캐스트가 그것을 "
                               f"INT64_MIN 으로 만든다.  정수에 clamp 하거나 "
                               f"`nan_to_num` 을 캐스트 앞에 둬라:  {t_[:70]}")

    if not bad:
        print(f"[8] NaN 안전 인덱싱  표 조회 함수가 nan/inf 에 안 죽는다 "
              f"(이번 검사에서 NaN 입력 {nan_seen} 건 감지 -- 계수기도 살아 있다)")
    return bad


def check_outcome_codes() -> list[str]:
    """[9] 판정 코드를 **엔진(`combat.py`) 하나에서만** 정한다.

    `outcome` 텐서는 엔진이 만든다 (`MUTUAL, TIMEOUT = 3, 4`).  그런데 같은 표를
    손으로 옮겨 적은 사본들이 `TIMEOUT, MUTUAL = 3, 4` 로 **반대**였다 -- 두 번
    (리그 열 이름, 그리고 보상).  보상 쪽은 동시격추에 `trade` 벌점이 안 붙고
    시간초과에 붙는 채로 학습됐다.  사본끼리는 서로 맞아서 `obs_verify` 대조도
    통과했다.  그래서 (a) 쓰는 쪽 값이 엔진과 같은지, (b) `gpu/` 소스에 순서를
    뒤집은 사본이 다시 생기지 않았는지 본다.
    """
    import re

    from gpu import combat as C
    from gpu import league as L
    from gpu import reward_t as R

    bad = []
    eng = {"KILL": C.KILL, "DIED": C.DIED, "MUTUAL": C.MUTUAL, "TIMEOUT": C.TIMEOUT}
    for k, v in eng.items():
        if getattr(R, k) != v:
            bad.append(f"[9] reward_t.{k} = {getattr(R, k)} 인데 엔진은 {v}")
    if R.NONE != C.RUNNING:
        bad.append(f"[9] reward_t.NONE = {R.NONE} 인데 엔진 RUNNING 은 {C.RUNNING}")
    names = C.OUTCOME_NAMES[1:]
    if tuple(R.OUTCOMES[1:]) != tuple(names):
        bad.append(f"[9] reward_t.OUTCOMES {R.OUTCOMES} 가 엔진 순서 {names} 와 다르다")
    if tuple(L.OUT_COLS[:4]) != tuple(names):
        bad.append(f"[9] league.OUT_COLS 앞 넷 {L.OUT_COLS[:4]} 가 엔진 순서 {names} 와 다르다")
    for c, n in zip(range(1, 5), names):
        if C.OUTCOME_NAMES[c] != n or getattr(C, n.upper()) != c:
            bad.append(f"[9] combat 자체가 어긋났다: {n} <-> {c}")

    # 순서를 뒤집은 **코드 -> 이름 표** (주석 줄과 이 파일은 뺀다 -- 경위를 적은
    # 글이다).  이름으로 도는 루프(`for k in ("died", "timeout", ...)`)는 무해하다.
    pat = re.compile(r'"kill"\s*,\s*"died"\s*,\s*"timeout"|\bTIMEOUT\s*,\s*MUTUAL\s*=')
    for f in sorted(HERE.glob("*.py")):
        if f.name == "guards.py":
            continue
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if line.lstrip().startswith("#"):
                continue
            if pat.search(line):
                bad.append(f"[9] {f.name}:{i} 판정 코드 순서를 뒤집은 사본: {line.strip()[:70]}")
    if not bad:
        print("[9] 판정 코드  보상·리그가 엔진 순서(kill/died/mutual/timeout)를 그대로 쓴다")
    return bad


def check_batch_ascii() -> list[str]:
    """[10] `.cmd`/`.bat` 는 ASCII 만, 줄끝은 CRLF.

    cmd 는 배치 파일을 UTF-8 이 아니라 **콘솔 코드페이지(이 PC 는 949)** 로 읽는다.
    `rem` 주석 안의 한글도 바이트가 갈려 줄이 쪼개지고, 조각이 명령으로 실행된다 --
    학습 창 맨 위에 "'?쇰룄'은(는) 내부 또는 외부 명령 ... 이 아닙니다" 가 떴다
    (2026-09-21).  규칙("배치 파일은 ASCII 만")은 CLAUDE.md 에 있었는데 파일이
    어기고 있었다.  글로만 두면 또 어긴다.
    """
    bad = []
    root = HERE.parent.parent
    files = [f for f in root.rglob("*") if f.suffix.lower() in (".cmd", ".bat")
             and ".git" not in f.parts and ".venv" not in f.parts]
    for f in files:
        b = f.read_bytes()
        hi = [i for i, line in enumerate(b.split(b"\n"), 1) if any(c > 127 for c in line)]
        if hi:
            bad.append(f"[10] {f.relative_to(root)} 에 ASCII 밖 바이트 (줄 {hi[:5]}) "
                       f"-- cmd 가 코드페이지로 읽어 줄이 깨진다")
        if b.count(b"\n") != b.count(b"\r\n"):
            bad.append(f"[10] {f.relative_to(root)} 줄끝이 CRLF 가 아니다")
    if not bad:
        print(f"[10] 배치 파일  {len(files)} 개 모두 ASCII · CRLF")
    return bad


def check_fused_fdm(n: int = 64, steps: int = 30) -> list[str]:
    """[12] 융합 커널(`fused_fdm.py`)이 torch 플랜트와 **같은 물리**인가.

    커널은 `combat_plant._substep` 과 그 아래 다섯 모듈을 줄 단위로 옮긴 **사본**이다.
    누가 torch 쪽 식을 고치고 커널을 안 고치면 학습(커널)과 검증(torch) 이 다른
    기체를 난다 -- 그리고 `fdm_verify` 는 기본이 torch 경로라 그것을 못 본다.
    그래서 여기서 둘을 fp64 로 30 결정 스텝 (= 180 서브스텝, 판 첫 스텝의 엔진 스냅
    포함) 굴려 **모든 상태**를 대조한다.  같은 식이면 1e-12 대, 식 하나가 달라지면
    곧바로 1e-6 위로 뛴다.

    🔴 **스텝마다 커널 쪽을 torch 상태로 다시 맞춘 뒤 한 스텝씩** 잰다.  그냥 나란히
    굴리면 1e-13 의 반올림 차이가 결정 스텝마다 두 배씩 자라 (피치 루프가 혼돈이다
    -- 같은 JSBSim 도 1e-6 kt 다르게 출발하면 200 초에 1.3 km 갈린다) 30 스텝이면
    1e-4 가 된다.  그것은 식의 차이가 아니다.

    커널이 읽고 쓰는 텐서가 배선의 상태 목록(`watched_tensors`)을 전부 덮는지도 본다
    -- 상태가 하나 늘었는데 커널이 모르면 그 상태만 영원히 초기값이다.
    """
    if not torch.cuda.is_available():
        print("[12] 융합 커널  -- GPU 가 없어 건너뜀")
        return []
    import combat as C
    import fused_fdm as FF
    bad = []
    dt = torch.float64
    engs = []
    for fused in (False, True):
        e = C.BatchEngine(n=n, device="cuda", dtype=dt, seed=5, model="full",
                          t_max=1e6)
        FF.detach(e.dyn)
        if fused:
            FF.attach(e.dyn)
        e.reset(seed=5)
        engs.append(e)
    et, ef = engs
    cover = {t.untyped_storage().data_ptr() for t in ef.dyn._fused._state_tensors()}
    for k, t in ef.dyn.watched_tensors().items():
        if t.untyped_storage().data_ptr() not in cover:
            bad.append(f"[12] 커널이 상태 `{k}` 를 모른다 -- fused_fdm._state_tensors 에 넣어라")

    def state(e):
        d = dict(e.dyn.watched_tensors())
        d["ap._state"] = e.dyn.ap._state
        for k in ("S", "health", "track", "t", "n_step"):
            d[k] = getattr(e, k)
        return d

    g = torch.Generator(device="cuda").manual_seed(7)
    worst, where = 0.0, ""
    for i in range(steps):
        for k, v in state(ef).items():          # 커널 쪽을 torch 상태로 맞춘다
            v.copy_(state(et)[k])
        a = torch.randint(0, 9, (n, 2), device="cuda", generator=g)
        et.step(None, a)
        ef.step(None, a)
        st, sf = state(et), state(ef)
        for k in st:
            x, y = st[k], sf[k]
            if x.dtype == torch.bool:
                if bool((x != y).any()):
                    bad.append(f"[12] 스텝 {i} `{k}` 불리언이 갈렸다")
                continue
            e_ = float((x.double() - y.double()).abs().max()
                       / (x.double().abs().max() + 1e-12))
            if e_ > worst:
                worst, where = e_, f"{k} @ 스텝 {i}"
    if worst > 1e-9:
        bad.append(f"[12] 융합 커널이 torch 플랜트와 갈렸다: 상대오차 {worst:.2e} ({where}) "
                   f"-- 한쪽 식만 고쳤다.  `fused_fdm._SRC` 를 torch 식에 맞춰라")
    if not bad:
        print(f"[12] 융합 커널  fp64 {steps} 결정 스텝 x {n} 판, 전 상태 최대 상대오차 "
              f"{worst:.1e} ({where})")

    # --- 조종간 플랜트(F16Stick) 의 공개 코어 커널 (fused_core.attach_stick) ----------
    # 오토파일럿 없는 코어가 torch F16Stick 과 같은지.  질량 세 구성(탱크 급유 끔 / 켬,
    # 학습 환경 표)을 fp64 로 한 번에 1~6 프레임씩, 스텝마다 torch 상태로 다시 맞춰 잰다.
    import fused_core as FK
    from f16_core import F16Stick
    cfgs = (("탱크", lambda k: F16Stick(k, "cuda", dt, lat0_deg=37.5)),
            ("탱크+급유", lambda k: F16Stick(k, "cuda", dt, lat0_deg=60.0, refuel=True)),
            ("학습 환경 표", lambda k: F16Stick.compat_gym(k, "cuda", dt)))
    gs = torch.Generator(device="cuda").manual_seed(13)
    ws = []
    for tag, mk in cfgs:
        ta, tb = mk(n), mk(n)
        pos = torch.zeros(n, 3, device="cuda", dtype=dt)
        pos[:, 2] = -(4000.0 + 5000.0 * torch.rand(n, device="cuda", dtype=dt, generator=gs))
        psi = torch.rand(n, device="cuda", dtype=dt, generator=gs) * 6.2 - 3.1
        vt = 150.0 + 150.0 * torch.rand(n, device="cuda", dtype=dt, generator=gs)
        if ta.fuel.ndim == 2:
            ta.reset(pos, psi, vt)
        else:
            S9 = torch.zeros(n, 9, device="cuda", dtype=dt)
            S9[:, 2] = -pos[:, 2]; S9[:, 5] = psi
            S9[:, 6] = vt * torch.sin(psi); S9[:, 7] = vt * torch.cos(psi)
            ta.reset_contract(S9)
        FK.attach_stick(tb)
        cover = {t.untyped_storage().data_ptr() for t in tb._fused.state() if t.numel()}
        for k, t in ta.watched_tensors().items():
            if k == "plant._cg_tank" and not ta._tank:
                continue                                   # 표 질량 모델은 안 쓰는 버퍼다
            if t.numel() and tb.watched_tensors()[k].untyped_storage().data_ptr() not in cover:
                bad.append(f"[12] 코어 커널이 F16Stick 상태 `{k}` 를 모른다 ({tag})")
        w0 = 0.0
        for i in range(12):
            for k, t in tb.watched_tensors().items():
                if t.numel():
                    t.copy_(ta.watched_tensors()[k])
            u = torch.rand(n, 4, device="cuda", dtype=dt, generator=gs) * 2 - 1
            u[:, 3] = u[:, 3].abs()
            sub = 1 + i % 6
            F16Stick.step(ta, u, sub)
            tb.step(u, sub)
            for k, x in ta.watched_tensors().items():
                y = tb.watched_tensors()[k]
                if not x.numel():
                    continue
                if x.dtype == torch.bool:
                    if bool((x != y).any()):
                        bad.append(f"[12] F16Stick 코어 커널 `{k}` 불리언이 갈렸다 ({tag})")
                    continue
                w0 = max(w0, float((x.double() - y.double()).abs().max()
                                   / (x.double().abs().max() + 1e-12)))
        ws.append(f"{tag} {w0:.1e}")
        if w0 > 1e-9:
            bad.append(f"[12] 코어 커널이 torch F16Stick 과 갈렸다 ({tag}): 상대오차 {w0:.2e} "
                       f"-- `fused_core._CORE` 를 torch 식에 맞춰라")
    if not bad:
        print(f"[12] 코어 커널 대 F16Stick  fp64 12 스텝 x 1~6 프레임 x {n} 기: " + ", ".join(ws))
    return bad


def check_stick_plant(n: int = 256, decisions: int = 30) -> list[str]:
    """[11] 조종간 플랜트(`f16_core.F16Stick`)가 FullDynamics 와 비트까지 같은가.

    F16Stick 은 FullDynamics 에서 오토파일럿만 뺀 **복사본**이다 (공개판이 이것을
    쓴다).  한쪽 물리만 고치면 두 플랜트가 갈라지는데 각자의 대조는 계속 통과할 수
    있다.  그래서 FullDynamics 가 프레임마다 실제로 쓴 스틱(`ap_cmd`)을 기록해
    F16Stick(학습 환경 설정)에 먹이고 상태 전부가 **정확히** 같은지 본다 -- 마스크
    리셋을 섞는다.  탱크 모델 F16Stick 의 상태 주소가 스텝을 건너 안 바뀌는지도 본다.
    """
    import math
    import combat_plant as P
    from f16_core import F16Stick

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device=dev).manual_seed(11)

    def contract():
        psi = torch.rand(n, 2, device=dev, generator=g) * 360.0 - 180.0
        v = 170.0 + torch.rand(n, 2, device=dev, generator=g) * 150.0
        s = torch.zeros(n, 2, 9, device=dev)
        s[..., 0] = torch.randn(n, 2, device=dev, generator=g) * 2000.0
        s[..., 1] = torch.randn(n, 2, device=dev, generator=g) * 2000.0
        s[..., 2] = 6096.0 + torch.randn(n, 2, device=dev, generator=g) * 300.0
        s[..., 5] = psi
        s[..., 6] = v * torch.sin(psi * math.pi / 180.0)
        s[..., 7] = v * torch.cos(psi * math.pi / 180.0)
        return s

    full = P.FullDynamics(n=n, device=dev)
    rec = []
    orig = full._substep

    def spy(*carry, first=False):
        rec.append(carry[6].clone())
        return orig(*carry, first=first)

    full._substep = spy
    stick = F16Stick.compat_gym(2 * n, device=dev)
    s0 = contract()
    s = s0.clone()
    full.reset(s)
    stick.reset_contract(s0.clone())
    gh = torch.tensor([-30.0, 0.0, 30.0], device=dev)
    gv = torch.tensor([-20.0, 0.0, 20.0], device=dev)
    ga = torch.tensor([-1000.0, 0.0, 1000.0], device=dev)
    reset_at = {decisions // 3, 2 * decisions // 3}
    worst = 0.0
    for t in range(decisions):
        if t in reset_at:
            m = torch.rand(n, device=dev, generator=g) < 0.1
            s2 = contract()
            s = torch.where(m[:, None, None], s2, s)
            full.reset(s, m)
            stick.reset_contract(s2.clone(), m.repeat_interleave(2))
        k0 = len(rec)
        pick = lambda grid: grid[torch.randint(0, 3, (n, 2), device=dev, generator=g)]
        s = full.step(s, pick(gh), pick(gv), pick(ga) * (t % 5 == 0))
        for j in range(6):
            stick.step(rec[k0 + j + 1] if j < 5 else full.ap_cmd.clone())
        a, b = full.rb, stick.rb
        worst = max([worst] + [(getattr(a, k) - getattr(b, k)).abs().max().item()
                               for k in ("pos_ned", "uvw", "quat", "pqr")]
                    + [(getattr(full, k) - getattr(stick, k)).abs().max().item()
                       for k in ("n2", "n2norm", "fuel", "ff_pps", "pitch_trim",
                                 "a_body", "wdot_i", "n_pilot")])
    bad = []
    if worst != 0.0:
        bad.append(f"[11] F16Stick 이 FullDynamics 와 갈라졌다 (최대차 {worst:.3e}) -- "
                   f"한쪽 `_substep` 만 고쳤는지 본다")
    # 탱크 모델 판의 주소 불변 (CUDA 그래프 안전)
    tk = F16Stick(8, device=dev)
    tk.reset(torch.tensor([[0.0, 0.0, -6096.0]] * 8, device=dev), torch.zeros(8, device=dev),
             torch.full((8,), 230.0, device=dev))
    u = torch.tensor([[0.2, 0.3, 0.0, 0.8]] * 8, device=dev)
    tk.step(u)
    ptr = {k: t.data_ptr() for k, t in tk.watched_tensors().items()}
    tk.step(u, substeps=6)
    moved = sorted(k for k, t in tk.watched_tensors().items() if t.data_ptr() != ptr[k])
    if moved:
        bad.append(f"[11] F16Stick 상태가 재대입됐다 (그래프에서만 틀린다): {moved}")
    if not bad:
        print(f"[11] 조종간 플랜트  판 {n} x 2, 결정 {decisions} (물리 {6 * decisions}), "
              f"리셋 2 회 -- FullDynamics 와 비트 동일, 탱크 모델 주소 불변 ({dev})")
    return bad


CHECKS = (
    ("상태 등록 누락", check_state_registry),
    ("질량표 이중 관리", check_mass_table),
    ("계약의 각속도 부재", check_contract_pqr),
    ("재대입 회귀", check_no_reassign),
    ("리그 보상 기준선", check_reward_weights),
    ("기록 이동성", check_run_dir_portable),
    ("이터 단조성", check_iter_monotonic),
    ("NaN 안전 인덱싱", check_nan_safe_index),
    ("판정 코드 일치", check_outcome_codes),
    ("배치 파일 ASCII", check_batch_ascii),
    ("조종간 플랜트 비트 동일", check_stick_plant),
    ("융합 커널 정합", check_fused_fdm),
)


def main() -> int:
    bad_all = []
    for label, fn in CHECKS:
        try:
            bad = fn()
        except Exception as e:                       # noqa: BLE001 -- 무엇이든 알려야 한다
            bad = [f"[{label}] 검사 자체가 실패했다: {e.__class__.__name__}: {e}"]
        mark = "OK  " if not bad else "FAIL"
        print(f"  {mark} {label}")
        for line in bad:
            print(f"        {line}")
        bad_all += bad
    print(f"\n{len(CHECKS) - len({b.split(']')[0] for b in bad_all})}/{len(CHECKS)} 통과"
          if bad_all else f"\n{len(CHECKS)}/{len(CHECKS)} 통과")
    return 1 if bad_all else 0


if __name__ == "__main__":
    raise SystemExit(main())
