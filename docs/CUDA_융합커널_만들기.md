# CUDA 융합 커널 만들기 -- F-16 물리를 커널 하나로 옮겨 90 배 빨라진 과정 (2026-09-23)

[학습 속도 최적화 방법론](학습속도_최적화_방법론.md) 의 "단계 4 커널 융합" 을 코드 수준으로
풀어 쓴 공부 자료다.  대상 코드는 `student/gpu/fused_core.py`(공개 가능한 물리 코어),
`student/gpu/fused_fdm.py`(오토파일럿 포함 학습용), `student/gpu/nvrtc.py`(컴파일러)이다
(`speed-max` 브랜치, 커밋 00b737c · 2a255bb).

용어는 원어를 두고 번역을 붙인다.  처음 보는 말은 방법론 문서의 [용어집](학습속도_최적화_방법론.md#1-용어집) 참고.

## 목차

1. [결과 먼저](#1-결과-먼저)
2. [왜 느렸나 -- PyTorch 연산 나열의 구조](#2-왜-느렸나)
3. [GPU 가 일하는 방식 최소한](#3-gpu-가-일하는-방식-최소한)
4. [설계: 스레드 하나 = 기체 하나, 상태는 레지스터에](#4-설계)
5. [코드 읽기: 커널 한 개의 뼈대](#5-코드-읽기)
6. [코드를 손으로 안 쓰는 법: codegen](#6-codegen)
7. [컴파일과 실행: NVRTC + torch](#7-컴파일과-실행)
8. [정합: 빨라져도 JSBSim 과 같게](#8-정합)
9. [왜 90 배인가 -- 메모리 왕복 셈](#9-왜-90-배인가)
10. [직접 해 보기: 작은 예제](#10-직접-해-보기)
11. [다음에 쓸 때의 순서](#11-다음에-쓸-때의-순서)

---

## 1. 결과 먼저

| (환경 65,472 = 기체 130,944, 짝지은 A/B) | PyTorch + CUDA 그래프 | 융합 커널 |
|---|---|---|
| 결정 한 스텝 (목표 갱신 + 물리 6 서브스텝) | 24.2 ms | **0.27 ms (90 배)** |
| 서브스텝 하나의 커널 수 | 1,049 개 | 1 개 (결정 한 스텝에 1 개) |
| JSBSim 프레임 대조 (`fdm_verify --check`) | 통과 | **같은 숫자로** 통과 |

조종간 입력판(오토파일럿 없음, fp32): 131,072 기에서 초당 **31.9 억 기체·프레임** --
CUDA 그래프 판(3,230 만)의 99 배.

---

## 2. 왜 느렸나

PyTorch 로 물리를 쓰면 이렇게 된다 (실제 코드를 줄인 것):

```python
alpha = torch.atan2(w, u)                     # 커널 1: w, u 읽고 alpha 쓰기
vt    = torch.sqrt(u*u + v*v + w*w)           # 커널 2~6: 곱 셋, 합 둘, sqrt
qbar  = 0.5 * rho * vt * vt                   # 커널 7~9
...                                           # 서브스텝 하나에 이런 줄이 1,049 개
```

**연산 하나 = 커널 하나**이고, 커널 하나마다 GPU 는

1. 입력 텐서 13 만 원소를 **GPU 메모리(VRAM)에서 읽고**
2. 한 줄 계산을 하고
3. 결과 13 만 원소를 **VRAM 에 다시 쓴다**.

다음 커널은 방금 쓴 것을 또 읽는다.  계산은 곱셈 한 번인데 메모리 왕복은 매번 수 MB 다.
CUDA 그래프로 파이썬과 launch 비용은 없앴지만 **이 왕복은 그대로**다.  이게 memory-bound
(메모리 한계)이고, 물리·관측처럼 **가벼운 원소별 연산이 수천 개 이어진 코드**의 전형이다.

---

## 3. GPU 가 일하는 방식 최소한

```
GPU ─ SM(스트리밍 멀티프로세서) 수십 개
       └ 각 SM: 레지스터 65,536 개(32 비트), 공유 메모리, L1 캐시
          └ 워프(warp) = 스레드 32 개가 같은 명령을 동시에 실행
블록(block) = 스레드 묶음 (여기선 128 개)  →  그리드(grid) = 블록 묶음
```

저장소의 속도 차이가 핵심이다 (대략의 순서):

| 저장소 | 속도 | 크기 | 누가 보나 |
|---|---|---|---|
| **register**(레지스터) | 가장 빠름 (사실상 공짜) | 스레드당 최대 255 개 | 그 스레드만 |
| L1 / shared memory | 빠름 | SM 당 수십~수백 KB | 블록 |
| L2 캐시 | 중간 | 수십 MB | 전체 |
| **global memory**(VRAM) | 느림 (~900 GB/s) | 16 GB | 전체 |

**요령은 하나다: VRAM 은 처음에 한 번 읽고 끝에 한 번 쓰고, 그 사이는 전부 레지스터에서.**

- **coalescing**(메모리 병합): 워프의 32 스레드가 **이웃한 주소**를 읽으면 한 번에 묶여서
  빠르다.  스레드 `i` 가 `x[i]` 를 읽는 모양(SoA, 구조체의 배열 대신 배열의 구조체)이 이상적.
- **occupancy**(점유율): SM 에 스레드가 많이 올라가야 메모리 대기를 다른 워프로 가린다.
  스레드당 레지스터를 너무 많이 쓰면 올라가는 스레드 수가 준다.  넘치면 **register spill**
  (레지스터 넘침 → 느린 local memory 로)이 난다.

---

## 4. 설계

### 4-1. thread per aircraft (스레드 하나 = 기체 하나)

물리는 기체끼리 **서로 안 본다** (두 기체의 상호작용은 물리 밖, 판정 쪽에 있다).  그래서
스레드 하나가 기체 하나를 맡아 **처음부터 끝까지** 계산하면 스레드끼리 기다릴 일이 없다.

```
스레드 i:  VRAM → 레지스터로 상태 읽기 (한 번)
           for 서브스텝 k = 1..6:
               보조량 → 오토파일럿 → FLCS → 엔진 → 공력 → 6-DOF 적분 → 질량
               (전부 레지스터 안)
           레지스터 → VRAM 으로 상태 쓰기 (한 번)
```

### 4-2. 상태를 구조체 하나로 모은다

스텝을 건너 살아남는 값 전부(약 64~70 개)를 `struct Core` 하나에 넣는다
(`fused_core.py` 383 행):

```cpp
struct Core {
    REAL pn, pe, pd, u, v, w, qw, qx, qy, qz, p, q, r;   // 위치·속도·자세(쿼터니언)·각속도
    bool fr;                                             // 막 리셋됐나
    REAL hu0x, ..., hp2z;                                // Adams-Bashforth 적분 이력 (18)
    REAL ail_pn, ele_pn, tef, i_roll, ...;               // FLCS 적분기·지연 버퍼 (18)
    REAL n2, n2norm, ff_pps, ptrim;                      // 엔진 스풀·연료유량
    REAL abx, aby, abz, wdx, wdy, wdz, npx, npy_, npz_;  // 직전 프레임 가속도 (다음 프레임 입력)
    REAL fuel;  // 또는 탱크 4 개 + 무게중심
};
```

지역 변수 `Core c;` 로 선언하면 컴파일러가 이것을 **레지스터에 올린다**.  "GPU 레지스터에
묶는다" 는 특별한 문법이 있는 게 아니라, **지역 변수로 들고 다니고 배열 인덱스로 접근하지
않는 것**이 그 방법이다 (동적 인덱스 배열은 레지스터에 못 올라가 local memory 로 간다).

### 4-3. 상태의 주인은 그대로 PyTorch

커널은 **새 버퍼를 만들지 않는다.**  PyTorch 플랜트가 이미 들고 있는 텐서
(`rb.pos_ned`, `rb.uvw`, `flcs._state`, …)의 포인터를 받아 **제자리에서** 읽고 쓴다.
그래서:

- 리셋(`reset()`)·검증 도구(`fdm_verify` 의 상태 심기)·주소 불변 검사가 **손 안 대고** 돈다.
- 켜고 끄기가 한 줄: `attach_stick(dyn)` / `detach(dyn)` -- 인스턴스의 `step` 만 바꿔 끼운다.
- 한 스텝씩 PyTorch 판과 번갈아 돌리며 대조할 수 있다 (8 절).

---

## 5. 코드 읽기

### 5-1. 커널 입구 (`fused_core.py` `_STICK_KERNEL`)

```cpp
extern "C" __global__ void __launch_bounds__(128)
stick_step(int N, int n_sub, CORE_ARGS, ..., const REAL* __restrict__ stick, ...)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // 이 스레드가 맡은 기체 번호
    if (i >= N) return;                               // 마지막 블록의 남는 스레드
    Core c;
    core_load(c, P, i, N);                            // VRAM → 레지스터 (한 번)
    const REAL s0 = stick[4*i], s1 = stick[4*i+1], s2 = stick[4*i+2], s3 = stick[4*i+3];
    #pragma unroll 1
    for (int k = 0; k < n_sub; ++k) {                 // 서브스텝
        Pre s;
        core_pre(c, s, E);                            // 보조량: 받음각·마하·대기·질량 ...
        core_post(c, s, E, h0, h1, h2, h3, ...);      // FLCS → 엔진 → 공력 → 적분
        h0 = s0; h1 = s1; h2 = s2; h3 = s3;           // JSBSim 이 이제 들고 있는 스틱
    }
    core_store(c, P, i, N);                           // 레지스터 → VRAM (한 번)
}
```

한 줄씩:

| 코드 | 뜻 |
|---|---|
| `extern "C"` | 이름을 C 식으로 두어 파이썬에서 `"stick_step"` 으로 찾게 |
| `__global__` | host 가 부르는 GPU 함수 (= 커널) |
| `__launch_bounds__(128)` | "블록은 128 스레드로만 부른다" 고 컴파일러에 약속 → 레지스터 배분을 그에 맞춘다 |
| `__restrict__` | 이 포인터들이 서로 겹치지 않는다는 약속 → 컴파일러가 읽기를 캐시·재배치할 수 있다 |
| `blockIdx.x * blockDim.x + threadIdx.x` | 전역 스레드 번호 = 기체 번호 |
| `#pragma unroll 1` | 서브스텝 루프를 펼치지 말 것 → 코드가 6 배로 불어 레지스터가 넘치는 것을 막는다 |
| `__device__ __forceinline__` | 도우미 함수는 전부 인라인 → 함수 호출 비용 없음, 레지스터 안에서 이어짐 |

### 5-2. 읽기·쓰기 (`core_load` / `core_store`)

```cpp
c.pn = P.pos[3*i]; c.pe = P.pos[3*i + 1]; c.pd = P.pos[3*i + 2];   // (N,3) 배열 -- AoS
c.ail_pn = f[0*N + i]; c.ele_pn = f[1*N + i]; ...                 // (18,N) 배열 -- SoA
```

- `pos` 는 PyTorch 쪽 모양이 `(N, 3)` 이라 이웃 스레드가 12 바이트씩 떨어진 곳을 읽는다
  (AoS -- 완벽한 병합은 아님).  FLCS 상태는 `(18, N)` 이라 이웃 스레드가 이웃 주소를 읽는다
  (SoA -- 이상적).
- 그래도 괜찮은 이유: **읽기·쓰기가 결정 한 스텝에 한 번뿐**이라, 전체 시간에서 차지하는
  몫이 작다.  PyTorch 모양을 바꾸지 않은 대가로 기존 도구가 전부 그대로 돈다.

### 5-3. 도우미 함수 -- PyTorch 연산을 그대로 흉내

```cpp
__device__ __forceinline__ REAL cl(REAL x, REAL lo, REAL hi) { ... }      // torch.clamp
__device__ __forceinline__ REAL tmin(REAL a, REAL b) { ... }              // torch.minimum (NaN 규칙까지)
__device__ __forceinline__ REAL tlerp(REAL s, REAL e, REAL w) {           // torch.lerp
    return (ABS(w) < (REAL)0.5) ? s + w * (e - s) : e - (e - s) * ((REAL)1 - w);
}
```

`torch.lerp` 가 w 크기에 따라 식을 **두 가지로** 쓰는 것까지 옮겼다 -- 그래야 끝자리가 맞는다.
"같은 식" 은 수학적으로 같은 게 아니라 **같은 순서로 반올림하는** 것이다.

### 5-4. 표 찾기 (공력 40 개 함수, 엔진 추력표)

```cpp
bracket(A1BP3, n, alpha, a1i3, a1t3);          // 구간 찾기 + 보간 가중치
REAL tv7 = lerp_t(A1D3[k*n + a1i3], A1D3[k*n + a1i3 + 1], a1t3);
REAL tv9 = interp2(A2D1, base, C, rowt, colt); // 2 차원 표 쌍선형 보간
```

표는 `__device__ const REAL A1D3[...] = {...};` 로 **커널 소스에 숫자로 박힌다**.  모든 스레드가
같은 표를 읽으므로 L1/L2 캐시에 올라가 거의 공짜로 읽힌다.

---

## 6. codegen

공력 함수 40 개, 표 수십 장, 상수 수백 개를 CUDA 로 **손으로 옮겨 적으면** 두 곳이 언젠가
갈라진다.  그래서 파이썬이 **CUDA 소스를 만들어 낸다** (`fused_core.py` `_aero_code`, `_tables`,
`core_source`):

```python
def _aero_code(aero, dbl):                       # PyTorch 공력 모듈의 표·구조를 읽어서
    for i, (var, n) in enumerate(tables_1d):
        code.append(f"int a1i{i}; REAL a1t{i}; bracket(A1BP{i}, {n}, X_{var}, a1i{i}, a1t{i});")
    ...
    code.append(f"REAL fn{f} = ({prod} * {tv}) * {lit(const[f], dbl)};")
    return decl, "".join(code)

src = core_source(dyn.aero, dyn.turbine, dyn.mass, dbl) + _STICK_KERNEL
```

- 숫자의 원본은 **PyTorch 모듈 하나**.  거기를 고치면 커널도 다시 생성된다.
- `REAL` 을 `float`/`double` 로 바꿔 **같은 소스를 두 번** 컴파일한다 -- fp32 는 학습용,
  fp64 는 검증용 (PyTorch fp64 와 1e-15 까지 맞는지 본다).
- 질량 모델(표 / 탱크 4 개)은 `#if MASS_TANKS` 로 갈라 **쓰지 않는 코드는 아예 안 들어간다**.

---

## 7. 컴파일과 실행

**NVRTC**(런타임 컴파일러)는 CUDA C++ 문자열을 **실행 중에** GPU 기계어(CUBIN)로 바꾼다.
PyTorch 가 이미 들고 다니므로 CUDA 툴킷·Visual Studio 설치가 필요 없다 (`nvrtc.py`):

```python
k = nvrtc.load(src, "stick_step", ["-std=c++17", "--fmad=false"])
#   1) 소스+옵션+GPU 세대로 해시 → 디스크 캐시에 CUBIN 이 있으면 그걸 쓴다
#   2) 없으면 nvrtcCompileProgram(--gpu-architecture=sm_120 ...) → CUBIN 저장
#   3) torch 의 모듈 로더로 올려 함수 핸들을 돌려준다

k(grid=((N + 127) // 128, 1, 1), block=(128, 1, 1),
  args=[N, n_sub, *state_tensors, env, stick, ...])      # 텐서는 data_ptr 로 넘어간다
```

- 실행은 **지금 스트림**에 올라가므로 `torch.cuda.graph` 캡처 안에서도 그대로 잡힌다 →
  롤아웃 전체 CUDA 그래프에 그냥 들어간다.
- 파이썬 실수는 C `double` 로 넘어간다 -- 커널 인자에 `float` 를 두면 값이 깨진다.

---

## 8. 정합

빨라진 대신 조용히 틀리면 소용없다.  검사를 **세 겹**으로 건다:

1. **커널 ↔ PyTorch, fp64, 매 스텝** (`guards.py` [12] 융합 대조) -- 스텝마다 커널 쪽을
   PyTorch 상태로 다시 맞춘 뒤 한 결정 스텝씩 돌려 모든 상태를 비교.  3.7e-13.  한쪽 식만
   고치면 바로 잡힌다.  (다시 맞추지 않고 나란히 굴리면 1e-13 이 결정 스텝마다 두 배씩 자라
   30 스텝에 1e-4 가 된다 -- 피치 루프가 혼돈이라서이고 식의 차이가 아니다.)
2. **음성 대조** -- PyTorch 쪽 오토파일럿 이득 하나(`k_nz`)를 일부러 0.1 % 바꾸면 검사가
   8.6e-3 으로 **실제로 실패하는지** (한 번 손으로 돌려 확인했다).
3. **커널 ↔ JSBSim** -- `fdm_verify --check --fused` 가 PyTorch 판과 **같은 숫자**.

`--fmad=false` 가 중요했다.  기본값에서 컴파일러는 `a*b+c` 를 FMA(곱셈-덧셈 합침, 반올림
한 번)로 묶는데, PyTorch 는 연산마다 커널이 따로라 **매번 반올림**한다.  FMA 를 끄자 fp32
한 결정 스텝 대조의 최대 상대오차가 2.2e-2 → 5.8e-5 로 줄었다 (오토파일럿 포화 분기가
뒤집히던 것이 사라졌다).  비용은 +2 %.

---

## 9. 왜 90 배인가

대략의 셈이다 (fp32, 기체 131,072, 결정 한 스텝 = 서브스텝 6):

**PyTorch 판**: 커널 하나가 원소당 평균 2 개 읽고 1 개 쓴다고 치면
```
12 바이트 × 131,072 기체 × 1,049 커널 × 6 서브스텝 ≈ 9.9 GB
9.9 GB ÷ 896 GB/s (5070 Ti 대역폭) ≈ 11 ms   ← 메모리만으로 드는 최소 시간
```
실측 24.2 ms 는 이 바닥에 커널 사이 틈·작은 커널의 비효율이 더해진 값이다.

**융합 판**: 상태 약 70 개를 한 번 읽고 한 번 쓴다
```
(70 읽기 + 70 쓰기) × 4 바이트 × 131,072 ≈ 73 MB
73 MB ÷ 896 GB/s ≈ 0.08 ms
```
실측 0.27 ms -- 이제 메모리 왕복이 아니라 **스레드 안의 긴 계산 사슬**이 시간을 정한다.
정확히는 이렇다: 커널이 스레드당 레지스터를 **255 개(상한)** 쓰고(local 32 B 만 넘친다 --
`cuFuncGetAttribute` 로 잰 값), 그래서 SM 하나에 블록 둘 = 워프 8 개만 올라간다 (점유율
약 17 %).  워프가 적으니 `atan2`·`pow` 같은 긴 명령과 표 읽기의 대기를 다른 워프로 못
가린다.  `__launch_bounds__(128, 3)` 처럼 레지스터를 조이면 워프는 늘지만 넘침(spill)이
생긴다 -- 결정 한 스텝이 이터당 26 ms 뿐이라 거기까지는 안 팠다.

메모리 왕복이 **약 130 분의 1** 로 줄었고, 그게 90 배의 정체다.  같은 이유로:
- **신경망의 GEMM 자체에는 이 효과가 작다** -- 큰 GEMM 은 연산 하나가 무거워 왕복 비중이
  원래 작다.  다만 GEMM **사이의** 원소별 연산(tanh, 머리 넷, 역전파의 tanh 미분·합)은 같은
  병이다: 그것을 GEMM 에필로그로 합친 `fused_mlp.py` 가 v2 경사 한 번을 27 -> 17.7 ms 로
  줄였다 (-34 %).
- **`torch.compile` 이 여기서 못 한 일** -- 표 찾기·분기가 많은 긴 사슬을 하나로 못 합쳤다
  (관측 7.35 → 8.84 ms 로 오히려 느려짐).

---

## 10. 직접 해 보기

같은 구조의 가장 작은 예 -- 원소별 연산 사슬 `y = sin(a*b + c) * exp(-a)` 를 커널 하나로:

```python
import torch, nvrtc                                  # student/gpu/nvrtc.py

src = r"""
extern "C" __global__ void __launch_bounds__(256)
fused(int N, const float* __restrict__ a, const float* __restrict__ b,
      const float* __restrict__ c, float* __restrict__ y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float ai = a[i], bi = b[i], ci = c[i];           // VRAM → 레지스터 (한 번)
    float x = ai * bi + ci;                          // 이하 전부 레지스터
    y[i] = sinf(x) * expf(-ai);                      // 레지스터 → VRAM (한 번)
}
"""
k = nvrtc.load(src, "fused", ["-std=c++17", "--fmad=false"])

N = 1 << 24
a, b, c = (torch.randn(N, device="cuda") for _ in range(3))
y = torch.empty_like(a)
k(grid=((N + 255) // 256, 1, 1), block=(256, 1, 1), args=[N, a, b, c, y])

ref = torch.sin(a * b + c) * torch.exp(-a)           # PyTorch 판: 커널 6 개 (곱·합·sin·부호·exp·곱)
print((y - ref).abs().max())                         # 정합 확인 먼저
```

해 볼 것:
1. `torch.cuda.Event` 로 두 판의 시간을 잰다 (sync 후).  연산을 20 개로 늘리면 차이가 어떻게 되나.
2. `--fmad=false` 를 빼고 오차가 어떻게 달라지나.
3. `__launch_bounds__` 와 블록 크기(128/256/512)를 바꿔 본다.
4. 입력을 `(N, 3)` AoS 와 `(3, N)` SoA 로 바꿔 읽기 속도를 비교한다 (coalescing).

---

## 11. 다음에 쓸 때의 순서

1. **PyTorch 판을 먼저 완성하고 정답 기준과 맞춘다** (이 프로젝트에선 JSBSim).  커널의 정답지다.
2. 프로파일로 **작은 원소별 커널이 수천 개**인지 확인한다 (아니면 융합 이득이 작다).
3. 스텝을 건너 사는 상태를 **전부** 목록으로 뽑는다 → `struct` 하나.  하나라도 빠지면 조용히 틀린다.
4. PyTorch 텐서를 제자리에서 쓰는 **attach/detach** 구조로 만든다 → 기존 도구가 그대로 산다.
5. 식은 **같은 순서로** 옮기고, 표·상수는 **codegen** 으로 원본에서 읽는다.
6. `REAL` 을 float/double 로 두 번 컴파일해 **fp64 로 PyTorch fp64 와 1e-12 이하**인지 먼저 본다.
7. `--fmad=false` 로 PyTorch fp32 와의 끝자리 차이를 줄인다.
8. 매 스텝 대조 검사 + 음성 대조를 **자동 검사**로 남긴다.
9. 짝지은 A/B 로 잰다.
10. 그 다음에야 최적화 (레지스터 수, 블록 크기, SoA 배치, 표를 shared memory 로 ...).
