"""공개판(`jsbsim-f16-cuda`)에만 쓰이는 글 -- `export_sim.py` 가 읽는다.

메인 저장소 주석은 이 저장소의 사정(학습 환경, 대조 이력)을 그대로 적고 있다.
공개판은 우리 프로젝트와 무관한 사람이 읽으므로 **코드는 한 글자도 안 바꾸고**
글만 바꾼다.  바꿀 원문(`old`)이 메인에서 사라지면 `export_sim.py` 가 실패한다 --
조용히 옛 글이 새지 않게.
"""

PKG = "jsbsim_f16_cuda"

INIT = '''"""Hand-written CUDA kernel implementation of JSBSim's F-16 flight model.

    from jsbsim_f16_cuda import F16Stick, attach_stick
    dyn = F16Stick(65536, device="cuda")      # state lives in torch tensors
    attach_stick(dyn)                         # dyn.step(stick, substeps) now runs the CUDA kernel

One CUDA thread flies one aircraft; one kernel launch advances every aircraft by
`substeps` physics frames (1/120 s each).  The kernel is CUDA C++ generated from the
model tables on first `attach_stick` and compiled at runtime with NVRTC (shipped with PyTorch),
so no CUDA toolkit or C++ compiler is needed.  PyTorch also provides a reference
implementation of the same equations (`F16Stick.step` without `attach_stick`), which
runs on CPU or GPU.

This is the F-16 model bundled with JSBSim 1.3.0 (f16.xml + F100-PW-229 + FLCS), not the
JSBSim engine: other aircraft files will not run.
"""
from .f16_core import F16Stick, TankMass, TrimGrid, gravity_j2_ms2  # noqa: F401

__version__ = "0.2.1"


def attach_stick(dyn):
    """Route `dyn.step` through the CUDA kernel (`fused_core.attach_stick`).  CUDA only."""
    from .fused_core import attach_stick as _attach
    return _attach(dyn)
'''

MODULE_DOCS = {}

MODULE_DOCS["f16_core.py"] = '''"""F-16 플랜트 -- 조종간 입력만으로 도는 배치 시뮬레이터.

JSBSim 1.3 의 F-16 모델을 한 프레임(1/120 s) 단위로 그대로 옮긴 계층들을 묶는다.

    FGAuxiliary 보조량   받음각·옆미끄럼각·마하·동압·교정대기속도, 조종석 하중배수
    연료유량             FGTurbine 연료소모와 그 변화율 제한 (`Seek`)
    TankMass             f16.xml 탱크 네 개(점질량)로 질량·관성·무게중심, 소모·급유
    TrimGrid             JSBSim `do_trim(1)` 을 (고도 x 속도 x 연료) 격자로 잰 표
    F16Stick             위 전부 + FLCS(`flcs.py`) + 공력(`aero.py`) + 엔진(`propulsion.py`)
                         + 6-DOF 적분(`rbdyn.py`) 을 한 프레임으로 묶은 플랜트

모든 상태는 배치 텐서이고 제자리로만 갱신한다 -- `F16Stick.step` 을 통째로 CUDA
그래프에 캡처할 수 있다 (`examples/bench.py`).
"""'''

MODULE_DOCS["rbdyn.py"] = '''"""6 자유도 강체 운동방정식 + 적분기.  전부 배치 텐서, 파이썬 루프 없음.

공력·추력 계수는 여기 없다 -- 이 모듈은 **body 축 힘[N]·모멘트[N*m] 를 받아 상태를
굴리는 일만** 한다.  계수 쪽과의 경계는 `Wrench` 하나다.

--------------------------------------------------------------------------
좌표계
--------------------------------------------------------------------------
내부 상태는 전부 NED/body 다::

    pos_ned   위치 [m]      북, 동, 아래 (아래 = -해면고도)
    uvw       body 속도 [m/s]
    quat      Tl2b 쿼터니언 (local NED -> body), 성분 순서 (w, x, y, z) -- JSBSim 과 같다
    pqr       body 각속도 [rad/s] (국소 NED 기준)

자세는 3-2-1 오일러 (psi -> theta -> phi).  편의용으로 ENU 9 값 형식
`[x 동, y 북, h 고도, phi, theta, psi, vx 동, vy 북, vz 위]` 로 넣고 빼는 함수
(`set_from_contract`, `reset_masked`, `to_contract`)도 둔다.

--------------------------------------------------------------------------
JSBSim 1.3.0 실측으로 확정한 사실
--------------------------------------------------------------------------
1. 적분기 (JSBSim 기본값, dt = 1/120 s)::

       rate/rotational       RectEuler        (pqr)
       rate/translational    AdamsBashforth2  (**관성계 속도**, u,v,w 가 아니다)
       position/rotational   RectEuler        (쿼터니언)
       position/translational AdamsBashforth3 (위치)

   병진 속도는 **동체축이 아니라 관성계(국소 NED)에서** 적분한다 (`FGPropagate::Run`
   이 관성 속도를 `vUVWidot` 으로 적분하고, 적분이 끝난 **새 자세**로 `vUVW` 를 다시
   만든다).  동체축에서 AB2 를 돌리면 연속시간에서는 같은 식인데 이산 다단계법에서는
   다르다 -- 과거 미분값이 **그때의 동체축** 좌표라, 기체가 도는 동안 그 사이
   회전(omega*dt)만큼 틀린 방향으로 외삽된다.  빠르게 롤하는 비행에서 JSBSim 자기
   기록으로 재면 동체축 AB2 는 프레임당 최대 0.10 ft/s 어긋나고, 국소 NED 의 AB2 는
   2.4e-4 ft/s 로 맞는다 (남는 것은 평평한 지구의 수송률 V/R).

   그래서 `integrator="jsbsim"` 이 기본이다.  RK4 가 "더 정확"하지만 맞춰야 할
   기준은 참값이 아니라 **JSBSim 궤적**이다.

2. `forces/fb*-total-lbs` 는 **중력을 포함하지 않는다.**  중력은 여기서 더한다.

3. 관성텐서의 비대각 성분은 `inertia/ixz-slugs_ft2` **값을 그대로** J[0,2] 에
   넣는다.  `f16.xml` 의 `negated_crossproduct_inertia="true"` 에 속아 부호를
   뒤집으면 각가속도 잔차가 1,700 배 튄다.  XML 의 ixx=9496 은 **빈 기체값**이고
   연료·조종사를 얹은 값은 다르다 (`f16_core.TankMass`).

4. 각가속도는 `J^-1 (M - w_i x J w_i)` 이고 `w_i` 는 **관성계 기준** 각속도
   = pqr + 지구자전분이다.

--------------------------------------------------------------------------
지구 모델 -- 평평한 지구 + 자전
--------------------------------------------------------------------------
위치는 기준 위도 `lat0_deg` 의 접평면에 둔다.  빼면 안 되는 두 항:

  * 코리올리 `-(pqr + 2*Omega_b) x uvw`.  **계수 2** 를 빠뜨리면 절반만 들어간다
    (450 kt 에서 v_dot 이 0.034 ft/s^2 틀린다 -- v_dot 전체의 26 배).
  * 자전 원심가속도의 연직 몫 Omega^2 R cos^2(lat) (g 의 약 0.2 %).  수평 몫은
    측지 연직 중력에 이미 흡수돼 있으므로 넣지 않는다 (넣으면 u_dot 이 나빠진다).

중력 크기는 `gravity` 로 받는다 (기본 `G0` = 위도 37.5665, 20,000 ft 의 JSBSim 값).
`f16_core.F16Stick` 은 자기 위도의 JSBSim J2 중력(`gravity_j2_ms2`)을 넘긴다.
고도에 따라서는 역제곱으로 늘인다.  뺀 것: 수송률(V/R), 지구 곡률에 의한 평면 왜곡.

--------------------------------------------------------------------------
질량
--------------------------------------------------------------------------
질량·관성은 **상태가 아니라 매 스텝 주입받는 입력**이다 (`step(wrench, mass_props)`).
연료가 줄거나 늘면 바뀌기 때문이다.  배치 텐서를 제자리로 갱신해 넘기면 CUDA
그래프와도 맞는다.
"""'''

MODULE_DOCS["f16_reference.py"] = '''"""JSBSim F-16 기준기 -- `jsbsim` 패키지(1.3.0)를 직접 세팅한다.

GPU 포팅을 대조할 **정답**이다.  JSBSim 프로퍼티만 쓴다.  기본은 JSBSim 표준 동작이다:
트림 뒤 조종은 트림값 그대로, 연료는 정상 소모, 급유 없음 (`refuel=True` 로 켠다).

JSBSim 을 조용히 틀리게 만드는 함정 다섯 개를 전부 막는다:

    1. `run_ic()` 도 `do_trim()` 도 엔진을 켜지 않는다 -> `set-running = 1`.
    2. `run_ic()` 는 FCS 적분기를 안 지운다 -> 스틱 0 뒤 `reset_to_initial_conditions(0)`.
       그 호출은 탱크도 XML 기본값으로 되돌리므로 **연료는 그 뒤에** 넣는다.
    3. 자세·각속도 초기조건을 전부 명시한다 (안 하면 직전 비행의 자세가 남는다).
    4. 위치는 `position/distance-from-start-*` 가 아니라 위경도에서 직접 평면으로 편다.
       위도는 **측지** 쪽을 쓰고 읽는다 (지심과 섞으면 0.19 도 = 20 km 어긋난다).
    5. `FGFDMExec` 의 루트 디렉터리를 명시한다 (다른 JSBSim 설치가 끼어든다).

조종 규약 (`set_controls`) -- "+ = 오른쪽 / 당김" 이다:

    fcs/aileron-cmd-norm  = clip(aileron, -1, 1)
    fcs/elevator-cmd-norm = -clip(elevator, -1, 1)     음수가 기수 올림이라 뒤집는다
    fcs/rudder-cmd-norm   = -clip(rudder, -1, 1)       양수가 왼쪽 요라 뒤집는다
    fcs/throttle-cmd-norm = clip(throttle, 0, 1)       1.0 = 애프터버너 최대
"""'''

MODULE_DOCS["f16_check.py"] = '''"""TankMass 대 JSBSim 점검, CUDA 커널 대 torch 점검.

    python -m jsbsim_f16_cuda.f16_check mass
    python -m jsbsim_f16_cuda.f16_check fused     # 커널 대 torch F16Stick (float64 / float32)

`mass`:

  1. 정적: 탱크 네 개에 무작위 연료를 넣고 `run_ic()` 한 뒤 JSBSim 의 weight, cg,
     ixx/iyy/izz/ixz 와 `TankMass.props` 를 비교한다.
  2. 동적: 무작위 스로틀로 날리며 매 프레임 JSBSim 이 쓴 연료유량으로
     `TankMass.advance` 를 한 걸음씩 밟아 탱크별 연료를 비교하고, 그 프레임
     JSBSim 이 보고한 질량·관성이 **직전 프레임 연료**의 `props` 와 같은지 본다
     (`FGMassBalance` 가 `FGPropulsion` 보다 먼저 돌고, 탱크 평행축 항은 그보다
     한 프레임 전 무게중심 기준이다).  급유 켬/끔, 외부탱크 포함/제외, 탱크가
     바닥나는 경우를 다 돈다.
"""'''

MODULE_DOCS["fdm_verify.py"] = '''"""비행모델을 JSBSim 과 **물리 프레임(1/120 s) 단위**로 대조한다.

여러 초를 돌려 궤적이 얼마나 벌어지는지 보는 지표는 혼돈에 잠겨서(같은 JSBSim 을
1e-6 kt 다르게 출발시켜도 수백 초 뒤에는 km 단위로 갈린다) **어느 항이 틀렸는지**를
못 짚는다.  여기서는 반대로 한다:

    JSBSim 의 한가운데 상태를 GPU 플랜트에 **통째로 심고 한 프레임만** 전진시켜
    중간량을 전부 대조한다.  누적이 없으니 남는 차이는 전부 모델 차이다.

두 엔진에 같은 원시 조종입력(aileron, elevator, rudder, throttle --
`f16_reference.JSBSimF16Ref.set_controls` 가 받는 그 값)을 물리 프레임마다 똑같이
먹이므로, 어긋나면 그것은 FCS·공력·추진·질량·적분기 중 하나다.

프레임 정렬 (이걸 틀리면 멀쩡한 모델이 틀려 보인다)
---------------------------------------------------
JSBSim `run()` 한 번의 결과를 읽으면 **행 k = (상태 S_k, 그 S_k 에서 계산한 힘)**
이다.  그 힘이 S_k -> S_{k+1} 을 만든다.  `F16Stick._substep` 도 같다: 들고 있는
상태에서 힘을 재고 그 힘으로 적분한다.  따라서 행 W 의 상태를 심으면

    GPU 프레임 j 의 힘·FCS·보조량  <->  JSB 행 W+j
    GPU 프레임 j 의 적분 결과 상태   <->  JSB 행 W+j+1

심어야 하는 것
--------------
상태만으로는 부족하다.  둘 다 한 프레임 이상의 이력을 들고 있다:

    rb.pos_ned/uvw/quat/pqr         행 W
    rb._hist["uvw"]/["pos"]         Adams-Bashforth 과거 미분값 (속도 칸은 **국소 NED**
                                    속도 미분이다 -- 속도를 관성계에서 적분한다).
                                    `_push` 가 [2]<-[1], [1]<-[0] 순으로 미므로
                                    **[0] 에 직전 프레임**을 넣어야 한다
    flcs 지연버퍼 9 개 + 면 위치 3 개  행 W-1 (FLCS 가 스스로 한 프레임 미룬다)
    n2, ff_pps                      행 W-1 (`turbine.step` 이 W 로 올린다)
    a_body, wdot_i                  행 W-1 (조종석 하중배수가 한 프레임 지연)
    탱크 4 개                        행 W-1 (질량은 직전 프레임까지 태운 연료로 잰다)
    탱크 항 기준 무게중심            행 W-2 의 탱크로 잰 무게중심
    pitch_trim                      행 W

쓰는 법
-------
    python -m jsbsim_f16_cuda.fdm_verify                   # 전체 표 (13 입력열 x 4 조건)
    python -m jsbsim_f16_cuda.fdm_verify --check           # 회귀 검사 (임계 넘으면 exit 1)
    python -m jsbsim_f16_cuda.fdm_verify --check --lat 60  # 다른 위도 (중력·자전 항)
    python -m jsbsim_f16_cuda.fdm_verify --dtype float32   # float32 정밀도로
    python -m jsbsim_f16_cuda.fdm_verify --prog ail_step --trace wdot,cgz

이 방법으로 찾아 고친 것 (`docs/porting_notes.md`, 방법과 결과는 `docs/verification.md`):

    코리올리 계수 2 누락        v_dot 3.4e-2 -> 1.4e-6 ft/s^2
    자전 원심가속도 누락        w_dot 7.0e-2 -> 2.0e-4 ft/s^2
    질량·무게중심을 연료 합계 표로 보간  ->  탱크 점질량 모델 (관성 3e-11)
    연료유량 변화율 제한 누락    200 초 누적 +300 lb -> +9 lb
"""'''

MODULE_DOCS["fused_core.py"] = '''"""F16Stick 을 CUDA 커널 하나로 -- 기체 하나 = 스레드 하나.

    dyn = f16_core.F16Stick(65536, device="cuda")
    fused_core.attach_stick(dyn)               # 이제 dyn.step(stick, substeps) 가 커널로 돈다

한 프레임의 계산(보조량 -> FLCS -> F100 터빈 -> 공력 -> 6-DOF -> 질량·연료)을 torch 판
`f16_core.F16Stick._substep` 과 **같은 식·같은 순서**로 CUDA C++ 로 옮겼다.  공력 계수표와
상수는 torch 모듈(`aero`, `propulsion`, `flcs`, `rbdyn`, `TankMass`)에서 **읽어 소스를
생성한다** -- 숫자를 두 군데 두지 않는다.  상태를 레지스터에 올린 채 `substeps` 프레임을
돌고 끝에 한 번 쓴다.  상태 텐서는 F16Stick 이 들고 있는 것을 **제자리에서** 읽고 쓰므로
`reset`, `state()`, 검증 도구가 그대로 돈다.

**NVRTC** 로 런타임 컴파일한다 (`nvrtc.py`, torch 가 들고 오는 라이브러리) -- CUDA 툴킷도
C++ 컴파일러도 필요 없다.  처음 한 번 컴파일하고 결과(CUBIN)를 디스크에 캐시한다.
`REAL=float` 와 `REAL=double` 로 따로 컴파일된다.

torch 판과 **비트까지** 같지는 않다 (torch 는 연산마다 결과를 한 번씩 반올림하고, 공력 축
합산이 행렬곱이다).  float64 로 대조하면 상대 1e-13 안이다.
"""'''

#: (파일, 원문, 공개판 글).  원문은 정확히 한 번 나와야 한다.
EDITS = [
    # ---------------------------------------------------------------- f16_core
    ("f16_core.py", """#: 조종석 눈점, 구조축 [in].  `reference/random.npz` 로 확인 (CG 앞 12.03 ft,
#: 위 2.76 ft).""", """#: 조종석 눈점, 구조축 [in] (f16.xml `EYEPOINT`).  무게중심 앞 약 12 ft, 위 약 2.8 ft."""),
    ("f16_core.py", """    \"\"\"`FGTurbine` 연료소모.  질량 램프 100 lb/s 에 대한 **보정항**이다.
""", """    \"\"\"`FGTurbine` 연료소모 [lb/s] 의 목표값.
"""),
    ("f16_core.py", """    종단 검증 담당이 21 점 **정상상태** 스윕에 소수 4 자리까지 맞춘 식이다.
    전에 쓰던 `0.8 + 0.9*aug` 근사는 밀리터리 20 % 과다 · AB 17 % 과소였고
    AB 를 계단이 아니라 비례로 봤다.  누적 -77 lb (t=60 s) 인데, **가장 틀리는
    구간이 첫 WEZ 진입 중앙값 37 s 와 겹쳐서** 교전 초반 기하를 건드렸다.

    `reference/random.npz` 로는 이 식을 확인할 수 없다 -- 그 데이터는 스로틀을
    마구 흔든 것이라 추력·N2·연료유량의 위상이 서로 어긋난다 (정상상태로 걸러도
    상대오차 중앙값 14 % 가 남는다).  정상상태 스윕이 필요하고 그것이 위 출처다.
""", """    JSBSim 21 점 **정상상태** 스윕에 소수 4 자리까지 맞춘 식이다.  AB 는 비례가
    아니라 계단이다.  스로틀을 흔든 과도 데이터로는 이 식을 확인할 수 없다 --
    추력·N2·연료유량의 위상이 서로 어긋나기 때문이다.
"""),
    ("f16_core.py", """    안 넣으면 GPU 가 **덜 먹는 게 아니라 더 먹는다** -- 연료가 곧 중량이고
    (`propulsion/refuel=1` 이 100 lb/s 로 채운다) 기체가 가벼워져 더 잘 돈다.
    200 초 누적 실측 (같은 스로틀 열을 두 엔진에 먹여 연료유량을 적분):""",
     """    안 넣으면 GPU 가 연료를 **더 먹는다** -- 연료가 곧 중량이라 기체 무게가
    어긋난다.  200 초 누적 실측 (같은 스로틀 열을 두 엔진에 먹여 연료유량을 적분):"""),
    ("f16_core.py", """    **표에서 보간하면 안 된다 -- 스위치다.**  `_TRIM_ROWS` 의 tef 열은 이 세
    값(0.9998 / 0 / -0.1)만 갖는데, 속도로 선형보간하면 문턱을 넘는 칸에서
    **어느 분기에도 없는 중간값**이 나온다.  325 kt / 20,000 ft 가 바로 그
    칸이라 0.4966 이 심겼었다 (JSBSim 실측 `fcs/tef-control` = 1.000).  뒷전
    플랩 킨매틱이 1/3 norm/s 라 **1.5 초 동안** 플랩이 절반만 펴진 채로 돌고,
    그 1.5 초가 첫 머지와 겹친다.  ace 대 ace 16,384 판에서 시간초과 11.8 ->
    14.0 % 를 움직인 것이 이 한 줄이다 (JSBSim 13.8 %).
""", """    **표에서 보간하면 안 된다 -- 스위치다.**  값이 세 개(0.9998 / 0 / -0.1)뿐인데
    속도로 선형보간하면 문턱을 넘는 칸에서 **어느 분기에도 없는 중간값**이 나온다
    (예: 325 kt / 20,000 ft 에서 0.4966, JSBSim 은 1.000).  뒷전 플랩 킨매틱이
    1/3 norm/s 라 그러면 **1.5 초 동안** 플랩이 절반만 펴진 채로 난다.
"""),
    ("f16_core.py", """    모른다.  `a_body` 는 **중력을 뺀** 공력+추력이라 수평비행에서 z 가 -1 이고,
    `AircraftState.nz` 는 그것을 뒤집은 +1 이다 (두 계층이 반대 부호를 쓴다).
""", """    모른다.  `a_body` 는 **중력을 뺀** 공력+추력이라 수평비행에서 z 가 -1 이다
    (JSBSim `accelerations/n-pilot-z-norm` 과 같은 부호).
"""),
    ("f16_core.py", """    `MassModel`(연료 합계 하나로 보간하는 표)과 같은 자리에 꽂힌다 --
    `props(fuel)` / `advance(fuel, flow_pps)` 인데 `fuel` 이 `(N, 4)` 탱크별 [lb] 다.
""", """    `props(fuel)` / `advance(fuel, flow_pps)` 이고 `fuel` 은 `(N, 4)` 탱크별 [lb] 다.
"""),
    ("f16_core.py", """    FullDynamics 와의 관계: `_substep` 이 `FullDynamics._substep` 과 같은 식, 같은
    순서이고 오토파일럿·목표만 빠졌다.  `F16Stick.compat_gym(...)` + `reset_contract`
    는 FullDynamics 와 같은 질량 표·트림 표·위도·중력을 쓰고, 그러면 FullDynamics 가
    실제로 쓴 스틱을 먹였을 때 **비트까지 같다** (`guards.py`).
    \"\"\"""", """    한 프레임 안의 계산 순서는 JSBSim 모델 실행 순서 그대로다 (`_substep`).
    `fdm_verify.py` 가 JSBSim 한가운데 상태를 심고 한 프레임씩 전부 대조한다.
    \"\"\""""),
    ("f16_core.py", """        \"\"\"강체를 뺀 나머지 상태를 트림 값으로 민다.  `FullDynamics.reset` 과 같은 식·순서.\"\"\"""",
     """        \"\"\"강체를 뺀 나머지 상태(FLCS 지연버퍼, 엔진, 연료, 직전 비력·스틱)를 트림 값으로 민다.\"\"\""""),
    ("f16_core.py", """            raise RuntimeError("reset() 은 탱크 질량 모델 전용이다 (표 모델은 reset_contract)")""",
     """            raise RuntimeError("reset() 은 탱크 질량 모델 전용이다")"""),
    ("f16_core.py", """        \"\"\"물리 한 프레임.  `FullDynamics._substep` 에서 오토파일럿만 뺀 같은 식·순서.\"\"\"""",
     """        \"\"\"물리 한 프레임.  JSBSim 모델 실행 순서: 질량 -> 보조량 -> FCS -> 추진 -> 공력 -> 적분.\"\"\""""),
    # ---------------------------------------------------------------- rbdyn
    ("rbdyn.py", """#: 지구 반지름 [m].  `jsbsim_f16.py:32` 와 같은 값을 쓴다.""",
     """#: 지구 반지름 [m] (역제곱 중력·원심가속도의 r)."""),
    ("rbdyn.py", """#: 교전장 중심 위도 [deg].  `aircombat_gym/core/envelope.py`""",
     """#: 위도를 안 주면 쓰는 기준 위도 [deg].  `G0` 가 이 위도의 값이다."""),
    ("rbdyn.py", """#: JSBSim 이 트림 직후 보고하는 값 (runtime `inertia/*`, 연료 3,000 lbs 포함).
#: XML 의 emptywt/ixx 가 아니다 -- 위 문서 3 번 참조.""",
     """#: JSBSim 이 트림 직후 보고하는 값 (runtime `inertia/*`, 기본 연료 3,000 lbs 포함).
#: `MassProps.f16_default` 가 쓴다.  XML 의 emptywt/ixx 가 아니다 -- 위 문서 3 번."""),
    ("rbdyn.py", """#: 계약 `(B, 2, 9)` 의 채널 이름.  순서를 바꾸면 상위 계층이 조용히 틀린다.""",
     """#: ENU 9 값 형식의 채널 이름."""),
    ("rbdyn.py", """    다섯 항목은 `(*batch,)` 텐서여야 한다 (기체마다 다른 값).  **질량은 상수가
    아니다** -- 환경이 `propulsion/refuel = 1` 로 계속 급유해서 90 s 에 +43 %
    까지 간다 (아래 모듈 문서 참조).  연료 모델을 가진 쪽이 매 스텝 갱신해서
    넣어 주면 된다.  제자리 갱신(`mp.mass.copy_(...)`)이면 그래프 캡처와도
    호환된다.""",
     """    다섯 항목은 `(*batch,)` 텐서여야 한다 (기체마다 다른 값).  질량은 연료에 따라
    변하므로 연료 모델(`f16_core.TankMass`)이 매 스텝 갱신해서 넘긴다.  제자리
    갱신(`mp.mass.copy_(...)`)이면 그래프 캡처와도 호환된다."""),
    ("rbdyn.py", """    `batch` 는 자유롭다.  우리 용도는 `(B, 2)` -- 판 B 개 x 기체 2 대.""",
     """    `batch` 는 자유롭다 (예: `(N,)` 기체 N 대, `(B, 2)` 두 대씩 B 묶음)."""),
    ("rbdyn.py", """        \"\"\"계약 9 개 -> (pos_ned, quat, uvw).  상태를 건드리지 않는 순수 함수.\"\"\"""",
     """        \"\"\"ENU 9 값 -> (pos_ned, quat, uvw).  상태를 건드리지 않는 순수 함수.\"\"\""""),
    ("rbdyn.py", """        \"\"\"계약 `(*batch, 9)` = [x,y,h,phi,theta,psi,vx,vy,vz] 로 **전체**를 놓는다.""",
     """        \"\"\"ENU 9 값 `(*batch, 9)` = [x,y,h,phi,theta,psi,vx,vy,vz] 로 **전체**를 놓는다."""),
    ("rbdyn.py", """        복원된다** -- 계약이 속도 벡터 전체를 주기 때문에 정보 손실이 없다.""",
     """        복원된다** -- 속도 벡터 전체가 들어 있기 때문에 정보 손실이 없다."""),
    ("rbdyn.py", """        주의: 계약에는 **각속도(p,q,r)가 없다.**  여기서는 0 으로 놓는다 --
        트림된 새 에피소드의 시작이라는 뜻이다.  에피소드 도중에 이걸 부르면
        각속도가 조용히 지워진다.  부분 리셋은 `reset_masked` 를 써라.""",
     """        주의: 9 값에는 **각속도(p,q,r)가 없다.**  여기서는 0 으로 놓는다 --
        트림된 새 비행의 시작이라는 뜻이다.  비행 도중에 이걸 부르면 각속도가
        조용히 지워진다.  부분 리셋은 `reset_masked` 를 써라."""),
    ("rbdyn.py", """        \"\"\"마스크가 켜진 판만 계약 상태 `s` 로 되돌린다.  나머지는 그대로 둔다.""",
     """        \"\"\"마스크가 켜진 기체만 ENU 9 값 `s` 로 되돌린다.  나머지는 그대로 둔다."""),
    ("rbdyn.py", """        `s`     `(*batch, 9)` 계약.  마스크가 꺼진 자리 값은 무시된다""",
     """        `s`     `(*batch, 9)` ENU 9 값.  마스크가 꺼진 자리 값은 무시된다"""),
    ("rbdyn.py", """        \"\"\"`(*batch, 9)` ENU 계약으로 내보낸다.\"\"\"""",
     """        \"\"\"`(*batch, 9)` ENU 9 값으로 내보낸다.\"\"\""""),
    # ---------------------------------------------------------------- flcs
    ("flcs.py", """120 Hz 로 도는 계층이고, 정책 -> 오토파일럿 -> **여기** -> 조종면 순이다.""",
     """120 Hz 로 도는 계층이고, 조종간 -> **여기** -> 조종면 순이다."""),
    ("flcs.py", """원본은 `C:\\\\...\\\\jsbsim\\\\aircraft\\\\f16\\\\f16.xml` 308~983 행.  아래 값은 전부
`reference/*.npz`(JSBSim 1.3.0 실측 200 채널)와 대조해서 확정한 것이다 --
`flcs_probe.py`, `flcs_probe2.py` 가 그 대조 스크립트고, `flcs_verify.py` 가
전체 궤적 검증이다.""", """원본은 JSBSim 패키지의 `aircraft/f16/f16.xml` 308~983 행.  아래 값은 전부
JSBSim 1.3.0 실측(200 채널)과 대조해서 확정한 것이고, `fdm_verify.py` 가 한 프레임
단위로 계속 확인한다 (조종면 여섯 개 오차 0)."""),
    ("flcs.py", """앉아 있는 것(`jsbsim_f16.py` 주석)이 여기서 나온다.  재현 대상이지 고칠 대상이 아니다.""",
     """앉아 있는 것이 여기서 나온다.  JSBSim 번들 f16 의 성질이라 재현 대상이지 고칠 대상이 아니다."""),
    ("flcs.py", """그리고 이 환경은 **착륙장치를 내린 채로 난다** (`gear/gear-pos-norm` = 1.0,
실측).  lef 스위치의 `gear == 0 -> 0.436` 분기가 그래서 통째로 죽고, 받음각
15 deg 를 넘겨도 앞전 플랩은 0.262 rad 에서 멈춘다.  공력의 착륙장치 항력도
상시 켜져 있다는 뜻이다 -- 공력 담당이 확인할 일.""",
     """그리고 JSBSim 번들 f16 은 로드 직후 **착륙장치가 내려가 있고**(`gear/gear-pos-norm`
= 1.0) 이 포팅도 그 상태로 고정이다.  lef 스위치의 `gear == 0 -> 0.436` 분기가
그래서 죽고, 받음각 15 deg 를 넘겨도 앞전 플랩은 0.262 rad 에서 멈춘다.  공력의
착륙장치 항력도 상시 켜져 있다 (`aero.AeroState.gear`)."""),
    ("flcs.py", """        # 착륙장치는 이 환경에서 상수다 (내려간 채).  텐서로 들 이유가 없다.""",
     """        # 착륙장치는 상수다 (내려간 채 -- 모듈 문서 참조).  텐서로 들 이유가 없다."""),
    ("flcs.py", """        `jsbsim_f16.py` 의 TRAP-2 가 바로 이것이다 -- `run_ic()` 는 FCS 적분기를
        안 지운다.  안 지우면 직전 판에서 세게 당긴 기체가 다음 판 첫 프레임에
        그 상태를 물고 시작한다.""",
     """        JSBSim 도 같은 함정이 있다 -- `run_ic()` 는 FCS 적분기를 안 지운다.  안
        지우면 직전 비행에서 세게 당긴 기체가 다음 비행 첫 프레임에 그 상태를 물고
        시작한다."""),
    ("flcs.py", """                             판이 제각각 끝나는 교전 루프는 이쪽을 써라.""",
     """                             기체마다 제각각 리셋되는 배치 루프는 이쪽을 써라."""),
    ("flcs.py", """            # 교전 루프가 매 프레임 부르는 경로라 여기가 빨라야 한다.""",
     """            # 배치 루프가 매 프레임 부르는 경로라 여기가 빨라야 한다."""),
    ("flcs.py", """        \"\"\"저장소 위층 규약("+ = pull / right") -> JSBSim `fcs/*-cmd-norm`.

        `aircombat_gym/core/backends/jsbsim_f16.py:124` 의 `set_controls` 와
        **같은 식**이다: 에일러론은 ±1 로 자르고, 엘리베이터와 러더는 자른 뒤
        부호를 뒤집고, 스로틀은 [0,1] 로 자른다.""",
     """        \"\"\"조종간 규약("+ = 당김 / 오른쪽") -> JSBSim `fcs/*-cmd-norm`.

        `f16_reference.JSBSimF16Ref.set_controls` 와 **같은 식**이다: 에일러론은 ±1 로
        자르고, 엘리베이터와 러더는 자른 뒤 부호를 뒤집고, 스로틀은 [0,1] 로 자른다."""),
    ("flcs.py", """        이 환경은 착륙장치가 내려가 있어 2) 가 죽고 15 deg 위로도 0.262 다.""",
     """        착륙장치가 내려가 있어(모듈 문서) 2) 가 죽고 15 deg 위로도 0.262 다."""),
    # ---------------------------------------------------------------- aero
    ("aero.py", """    기본값은 **이 환경의 실측값**이지 "깨끗한 공중전 형상"이 아니다.

      gear = 1.0        `aircombat_gym` 은 착륙장치를 **올리지 않는다.**
                        `gear/gear-pos-norm` 이 전 구간 1.0 으로 실측됐고
                        CDgear 가 0.027 -- 순항 총항력의 **절반**이다.""",
     """    기본값은 **JSBSim 번들 f16 을 로드한 직후의 실측값**이지 "깨끗한 형상"이 아니다.

      gear = 1.0        착륙장치가 **내려가 있다** (`gear/gear-pos-norm` = 1.0).
                        CDgear 가 0.027 -- 순항 총항력의 **절반**이다."""),
    ("aero.py", """            self.gear = z + 1.0             # 실측: 이 환경은 기어를 내린 채 난다""",
     """            self.gear = z + 1.0             # 실측: 번들 f16 은 기어를 내린 채 시작한다"""),
    # ---------------------------------------------------------------- propulsion
    ("propulsion.py", """스로틀 규약 (jsbsim_f16.py:18 의 실측과 같다)""",
     """스로틀 규약 (JSBSim 실측)"""),
    # ---------------------------------------------------------------- validate_aero
    ("validate_aero.py", """    **FCS 상태를 그대로 둔다**(jsbsim_f16.py 의 TRAP-2 가 바로 그 얘기다).""",
     """    **FCS 상태를 그대로 둔다** (`f16_reference` 함정 2 번)."""),
    # ---------------------------------------------------------------- rbdyn_validate
    ("rbdyn_validate.py", """from aircombat_gym.core.backends.jsbsim_f16 import JSBSimF16  # noqa: E402""",
     """from jsbsim_f16_cuda.f16_reference import JSBSimF16Ref  # noqa: E402


def JSBSimF16():
    \"\"\"`rbdyn` 기본 위도(`CENTER_LAT_DEG`)에 맞춘 JSBSim 표준 기준기.\"\"\"
    from jsbsim_f16_cuda.rbdyn import CENTER_LAT_DEG
    return JSBSimF16Ref(lat0_deg=CENTER_LAT_DEG, lon0_deg=126.978)"""),
    ("flcs.py", """기수 올림이고 `fcs/rudder-cmd-norm` 은 양수가 좌선회다.  저장소 위층 규약
    ("+ = pull / right") 에서 오려면 `from_stick()` 을 써라.  `n_pilot_z_norm`
    도 JSBSim 부호 그대로 -- **수평비행에서 -1** 이다 (`AircraftState.nz` 는
    이미 뒤집힌 값이므로 그대로 넣으면 안 된다).""",
     """기수 올림이고 `fcs/rudder-cmd-norm` 은 양수가 좌선회다.  조종간 규약
    ("+ = 당김 / 오른쪽") 에서 오려면 `from_stick()` 을 써라.  `n_pilot_z_norm`
    도 JSBSim 부호 그대로 -- **수평비행에서 -1** 이다 (+1 g 로 뒤집은 하중배수를
    그대로 넣으면 안 된다)."""),
    ("rbdyn_validate.py", """        # 위치는 백엔드와 같은 국소 접평면 투영을 쓴다 (jsbsim_f16.py:207-210)""",
     """        # 위치는 기준기(`f16_reference.JSBSimF16Ref.xy`)와 같은 국소 접평면 투영을 쓴다"""),
    ("rbdyn_validate.py", """    축별 차이만 보면 멀쩡한데 튄 것처럼 보인다 (jsbsim_f16.py TRAP-5).""",
     """    축별 차이만 보면 멀쩡한데 튄 것처럼 보인다 (수직 근처 오일러 특이점)."""),
    ("fdm_verify.py", 'print(f"비행모델 프레임 단위 대조 (오토파일럿 없음, ',
     'print(f"비행모델 프레임 단위 대조 (원시 조종입력, '),
    ("fdm_verify.py", '같은 대조를 **CUDA 융합 커널**로 (`gpu/fused_core.py`, 학습 경로는 `gpu/fused_fdm.py`).',
     '같은 대조를 **CUDA 융합 커널**로 (`fused_core.py`).'),
    # ---------------------------------------------------------------- CUDA 커널
    ("fused_core.py", '''_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
''', ""),
    ("fused_core.py", "# 단위 (f16_core / combat_plant 와 같은 값 -- 거기서 읽을 수 있으면 읽는다)",
     "# 단위 (f16_core 와 같은 값)"),
    ("fused_core.py", "// 한 프레임의 앞부분이 뒷부분(과 오토파일럿)에 넘기는 값",
     "// 한 프레임의 앞부분이 뒷부분에 넘기는 값"),
    ("fused_core.py", "코어 커널 인자 순서의 상태 텐서 (FullDynamics / F16Stick 공통).",
     "코어 커널 인자 순서의 상태 텐서."),
    ("fused_core.py", '''#: `--fmad=false` -- 곱·합을 따로 반올림한다 (FMA 로 묶지 않는다).  torch 는 연산마다
#: 커널이 따로라 결과를 fp32 로 한 번씩 내리므로 이쪽이 torch 에 더 가깝다: fp32 한 결정
#: 스텝 대조에서 계약 값 비트 일치 67 -> 78 %, 최대 상대오차 2.2e-2 -> 5.8e-5 (오토파일럿
#: 포화 분기가 뒤집히던 것이 사라진다).  비용은 +2 % (0.56 -> 0.57 ms, 환경 65,472).
#: 코드 구조를 바꿔도 결과가 안 흔들린다는 덤도 있다 (FMA 묶음은 컴파일러가 정한다).''',
     '''#: `--fmad=false` -- 곱·합을 따로 반올림한다 (FMA 로 묶지 않는다).  torch 는 연산마다
#: 결과를 한 번씩 반올림하므로 이쪽이 torch 에 더 가깝다 (float32 에서 포화 분기가 torch 와
#: 다르게 뒤집히는 일이 줄어든다).  비용은 약 2 %.  코드 구조를 바꿔도 결과가 안 흔들린다는
#: 덤도 있다 (FMA 묶음은 컴파일러가 정한다).'''),
    ("nvrtc.py", '"aircombat_nvrtc_cache")', '"jsbsim_f16_cuda_nvrtc")'),
]
