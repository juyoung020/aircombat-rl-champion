"""검증 갠틀릿 신경망 전부를 **커널 한 번** 으로 (2026-11-26, `val_kernel`).

우리 정책 (개체 M 개) 과 정책 상대 전부 (Tanh 몸통 128 ~ 1024, v3 잔차, 연속 c512, 9 -> 27 `to_run_grid`,
공유 정책 relu) 의 모든 층 모든 타일을 한 격자 (`mlp_all`) 로 받는다.  작업표 `jobs` (망 x 층 한 줄) + 타일표
(작업, 행 타일, 열 타일, 기다릴 셈 칸, 그 값, 알릴 셈 칸), 그래프 안에서 주소 고정.

* 층 사이: 층 L 타일은 같은 망 같은 행 타일의 층 L-1 열 타일이 모두 끝나기를 셈 칸 (`cnt`, gpu 범위 acquire /
  release) 으로 기다린다.  활성값은 L2 (fp16 `h16`, 잔차 망은 fp32 `h32`).  타일표 순서는 목록 스케줄링 흉내
  (`_schedule`, 남은 사슬이 긴 타일 먼저) 라 위상 순서이고, 기다리는 블록은 언제나 먼저 발사된 블록을 기다린다.
  마지막으로 끝나는 블록이 셈 칸을 0 으로 되돌린다.
* 행마다 층 사이를 smem 에 두는 융합 (행 타일 하나가 망 전부) 은 넣지 않았다: 상대 망은 행이 256 뿐이라 행 타일을
  잘게 쪼갤수록 무게 (1024 폭 망 하나 2 ~ 7 MB) 를 그만큼 더 읽고, 흉내로 본 이 묶음의 길이는 일 / 자리 하한의
  1.05 배라 (사슬이 길이를 정하지 않는다) 층 사이 smem 이 줄일 몫은 L2 왕복 (행 타일당 수십 KB) 뿐이다.

타일 둘 (같은 커널, 작업 플래그로 가른다):

    은닉층 128 x 128: bias -> tanh / relu (-> + 잔차) -> fp16 (다음 층 입력), 잔차 망은 fp32 사본도
    마지막 층 128 x 32: logits -> 행마다 argmax (처음 나온 최대) 를 그 자리에서 행동으로
      * 우리 정책 -- `act[perm[r]] = argmax` (`act.index_copy_(0, perm, me.act(...))` 와 같은 자리)
      * 이산 상대 -- `idx[e] = argmax`, `d[e, :2] = 격자표[argmax]` (`C.decode_action` 과 같은 값)
      * 연속 상대 -- `d[e, :2] = clamp(z, -1, 1) x (30, 20)`, `idx[e] = NOOP`

첫 층은 A 타일을 입력 fp32 에서 바로 읽어 (행 번호표 · 보폭 · v2 정규화 `clamp((x - shift) x scale)`, K 밖은 0)
fp16 (가까운 짝수) 으로 smem 에 넣는다.

텐서 코어 `mma.sync m16n8k16` (fp16 입력 · fp32 누적), cp.async 두 단 파이프라인.  가중치는 미리 fp16
`[N 올림][K 올림 32]` (nn.Linear 꼴) 로 둔다.  출력 한 칸의 계산은 언제나 acc = 0 에서 k 16 칸씩 오름차순 mma 라
타일 모양 · 발사 순서 · 묶음 크기와 상관없이 비트 같다.  fp32 cuBLAS 와는 반올림이 달라 판 단위는 갈릴 수 있다
(허용 -- 문서).
"""
from __future__ import annotations

import struct

import torch

from gpu import nvrtc

NF = 28                       # 작업 한 줄의 칸 수 (int64)
BM, BK = 128, 32
BN_H, BN_O = 128, 32          # 은닉층 · 마지막 층 타일 열 수

_SRC = r"""
#include <cuda_fp16.h>
#define BM 128
#define BK 32
#define AP 40          // smem 행 폭 (half) -- 은행 충돌 피하기
#define NF 28
#ifndef MINB
#define MINB 2         // SM 마다 블록 수 (레지스터 상한)
#endif
#ifndef NS
#define NS 2           // cp.async 단 수
#endif
#define TF 6           // 타일 한 줄: 작업 · 행 타일 · 열 타일 · 기다릴 셈 칸 · 그 값 · 알릴 셈 칸
typedef long long i64;

__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
    unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    int n = ok ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(d), "l"(src), "r"(n));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

template <int BN>
__device__ __forceinline__ void tile(const i64* __restrict__ J, const int mt, const int nt,
                                     __half (*As)[BM * AP], __half (*Bs)[128 * AP], const float** xrs) {
    constexpr int WARPS_M = BN == 128 ? 4 : 8, WARPS_N = 8 / WARPS_M;
    constexpr int WM = BM / WARPS_M, WN = BN / WARPS_N, MI = WM / 16, NI = WN / 8;
    const __half* A = (const __half*)J[0];
    const int M = (int)J[3];
    const __half* W = (const __half*)J[5];
    const int Kp = (int)J[6];
    const float* bias = (const float*)J[7];
    const int N = (int)J[8];
    __half* Y16 = (__half*)J[9];
    const i64 ldy = J[10];
    const int flags = (int)J[11];
    const float* R = (const float*)J[12];
    float* Y32 = (float*)J[13];
    // 첫 층 (flags & 32): A = 입력 fp32 (J[24] 주소 · J[25] 행 보폭 · J[26] 행 번호표 · J[27] 칸 수), flags & 4 면 정규화
    const float* X = (const float*)J[24];
    const i64 ldx = J[25];
    const i64* xmap = (const i64*)J[26];
    const int K0 = (int)J[27];
    const float* shift = (const float*)J[14];
    const float* scale = (const float*)J[15];
    const float clipv = __int_as_float((int)J[4]);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = (warp / WARPS_N) * WM, wn = (warp % WARPS_N) * WN;
    const int gid = lane >> 2, tig = lane & 3;
    const int row0 = mt * BM, col0 = nt * BN;

    float acc[MI][NI][4];
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NI; j++)
#pragma unroll
            for (int k = 0; k < 4; k++) acc[i][j][k] = 0.f;

    // 첫 층 (flags & 32): 스레드는 칸 c = tid % 32, 행 tid / 32 + 8 q (q < 16).  행 주소는 smem 표 (`xrs`, 타일 머리에 한 번),
    // 다음 단 값은 지금 단 mma 앞에 레지스터로 읽어 두고 (fetch) mma 뒤 smem 에 fp16 으로 (put).  K 밖 · M 밖은 0.
    const bool f32in = flags & 32;
    float xv[16];
    if (f32in) {
        if (tid < BM) {
            int gr = row0 + tid;
            xrs[tid] = gr < M ? X + (xmap ? xmap[gr] : (i64)gr) * ldx : nullptr;
        }
        __syncthreads();
    }
    auto fetch = [&](int k0) {
        const int gc = k0 + (tid & 31);
        const bool ok = gc < K0;
        float sh = 0.f, sc = 0.f;
        if (ok && (flags & 4)) { sh = shift[gc]; sc = scale[gc]; }
#pragma unroll
        for (int q = 0; q < 16; q++) {
            const float* r = xrs[(tid >> 5) + 8 * q];
            float v = (ok && r) ? r[gc] : 0.f;
            if (ok && (flags & 4) && r) v = fminf(fmaxf((v - sh) * sc, -clipv), clipv);
            xv[q] = v;
        }
    };
    auto put = [&](int st) {
#pragma unroll
        for (int q = 0; q < 16; q++) As[st][((tid >> 5) + 8 * q) * AP + (tid & 31)] = __float2half_rn(xv[q]);
    };
    auto load = [&](int st, int k0) {
        if (!f32in) {
#pragma unroll
        for (int q = 0; q < 2; q++) {                       // A 128 x 32 = 16 B 조각 512 개
            int ch = tid + q * 256, r = ch >> 2, c = (ch & 3) * 8;
            int gr = row0 + r;
            bool ok = gr < M;
            cp16(&As[st][r * AP + c], A + (i64)(ok ? gr : 0) * Kp + k0 + c, ok);
        }
        }
#pragma unroll
        for (int q = 0; q < (BN * 4 + 255) / 256; q++) {    // B BN x 32
            int ch = tid + q * 256;
            if (ch < BN * 4) {
                int r = ch >> 2, c = (ch & 3) * 8;
                cp16(&Bs[st][r * AP + c], W + (i64)(col0 + r) * Kp + k0 + c, true);
            }
        }
    };

    // NS 단 파이프라인: 단 kt 를 계산하는 동안 kt + NS - 1 단을 cp.async 로 (묶음은 늘 commit -- 셈 고르게).
    // 첫 층 A 는 한 단 앞을 레지스터로 (fetch -> mma 뒤 put).  단 (kt+1)%NS 를 마지막으로 읽은 것은 kt+1-NS 단 (NS >= 2).
    const int KT = Kp / BK;
    if (f32in) { fetch(0); put(0); }
#pragma unroll
    for (int s = 0; s < NS - 1; s++) {
        if (s < KT) load(s, s * BK);
        cp_commit();
    }
    for (int kt = 0; kt < KT; kt++) {
        cp_wait<NS - 2>();
        __syncthreads();
        const int st = kt % NS;
        if (kt + NS - 1 < KT) load((kt + NS - 1) % NS, (kt + NS - 1) * BK);
        cp_commit();
        const bool more = kt + 1 < KT;
        if (more && f32in) fetch((kt + 1) * BK);
        const __half* as = As[st];
        const __half* bs = Bs[st];
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            unsigned a[MI][4], b[NI][2];
            // ldmatrix -- 레지스터에 드는 값은 32 비트 낱 읽기와 같다 (mma 조각 배치 그대로)
#pragma unroll
            for (int i = 0; i < MI; i++) {
                const __half* p = &as[(wm + i * 16 + (lane & 15)) * AP + ks + (lane >> 4) * 8];
                unsigned ad = (unsigned)__cvta_generic_to_shared(p);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a[i][0]), "=r"(a[i][1]), "=r"(a[i][2]), "=r"(a[i][3]) : "r"(ad));
            }
#pragma unroll
            for (int j = 0; j < NI; j += 2) {
                const __half* p = &bs[(wn + (j + (lane >> 4)) * 8 + (lane & 7)) * AP + ks + ((lane >> 3) & 1) * 8];
                unsigned ad = (unsigned)__cvta_generic_to_shared(p);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b[j][0]), "=r"(b[j][1]), "=r"(b[j + 1][0]), "=r"(b[j + 1][1]) : "r"(ad));
            }
#pragma unroll
            for (int i = 0; i < MI; i++)
#pragma unroll
                for (int j = 0; j < NI; j++)
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[i][j][0]), "+f"(acc[i][j][1]), "+f"(acc[i][j][2]), "+f"(acc[i][j][3])
                        : "r"(a[i][0]), "r"(a[i][1]), "r"(a[i][2]), "r"(a[i][3]), "r"(b[j][0]), "r"(b[j][1]));
        }
        if (more && f32in) put((kt + 1) % NS);      // 이 단을 읽는 쪽은 다음 고리 머리 __syncthreads 뒤
    }
    cp_wait<0>();

    if (!(flags & 8)) {
        // 은닉층: bias -> tanh (-> + 잔차 fp32) -> fp16 (다음 층 입력) (+ fp32 사본, 잔차 망)
#pragma unroll
        for (int i = 0; i < MI; i++)
#pragma unroll
            for (int j = 0; j < NI; j++)
#pragma unroll
                for (int hh = 0; hh < 2; hh++) {
                    int gr = row0 + wm + i * 16 + gid + hh * 8;
                    int gc = col0 + wn + j * 8 + tig * 2;
                    if (gr >= M || gc >= N) continue;
                    bool two = gc + 1 < N;
                    float v0 = acc[i][j][hh * 2 + 0] + bias[gc];
                    float v1 = two ? acc[i][j][hh * 2 + 1] + bias[gc + 1] : 0.f;
                    if (flags & 16) { v0 = fmaxf(v0, 0.f); v1 = fmaxf(v1, 0.f); }     // relu (공유 정책)
                    else { v0 = tanhf(v0); v1 = tanhf(v1); }
                    if (flags & 2) {                 // 잔차 -- 같은 실행의 앞 층이 쓴 값 (L2 에서)
                        v0 = __ldcg(&R[(i64)gr * N + gc]) + v0;
                        if (two) v1 = __ldcg(&R[(i64)gr * N + gc + 1]) + v1;
                    }
                    if (Y32) {
                        Y32[(i64)gr * N + gc] = v0;
                        if (two) Y32[(i64)gr * N + gc + 1] = v1;
                    }
                    *reinterpret_cast<__half2*>(&Y16[(i64)gr * ldy + gc]) = __floats2half2_rn(v0, v1);
                }
        return;
    }
    // 마지막 층: smem 에 logits -> 행마다 argmax (처음 나온 최대) / 연속 -> 행동
    __syncthreads();
    float* Cs = reinterpret_cast<float*>(&As[0][0]);        // BM x (BN + 1) fp32 <= As
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NI; j++)
#pragma unroll
            for (int h = 0; h < 4; h++) {
                int r = wm + i * 16 + gid + (h >> 1) * 8;
                int c = wn + j * 8 + tig * 2 + (h & 1);
                int gc = col0 + c;
                Cs[r * (BN + 1) + c] = acc[i][j][h] + (gc < N ? bias[gc] : 0.f);
            }
    __syncthreads();
    if (tid < BM) {
        int gr = row0 + tid;
        if (gr < M) {
            const int mode = (int)J[16];
            i64* oidx = (i64*)J[17];
            float* od = (float*)J[18];
            const float* tab = (const float*)J[19];
            const i64* omap = (const i64*)J[20];
            const float* rowv = &Cs[tid * (BN + 1)];
            if (mode == 2) {
                float u0 = fminf(fmaxf(rowv[0], -1.f), 1.f), u1 = fminf(fmaxf(rowv[1], -1.f), 1.f);
                od[(i64)gr * 3 + 0] = u0 * __int_as_float((int)J[21]);
                od[(i64)gr * 3 + 1] = u1 * __int_as_float((int)J[22]);
                oidx[gr] = J[23];
            } else {
                int best = 0;
                float bv = rowv[0];
                for (int c = 1; c < N; c++)
                    if (rowv[c] > bv) { bv = rowv[c]; best = c; }
                if (mode == 0) {
                    oidx[omap[gr]] = best;
                } else {
                    oidx[gr] = best;
                    od[(i64)gr * 3 + 0] = tab[best * 2 + 0];
                    od[(i64)gr * 3 + 1] = tab[best * 2 + 1];
                }
            }
        }
    }
}

__device__ __forceinline__ int ld_acq(const int* p) {
    int v;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// 모든 망의 모든 층을 한 번에.  타일 줄 = (작업, 행 타일, 열 타일, 기다릴 셈 칸, 그 값, 알릴 셈 칸).  층 L 타일은 같은 망 같은
// 행 타일의 층 L-1 타일이 모두 끝나기를 (셈 칸 == 앞 층 열 타일 수) 기다린다 -- 기다리는 쪽은 언제나 블록 번호가 더 뒤라
// (타일표가 위상 순서) 먼저 발사된 블록을 기다린다.  마지막으로 끝나는 블록이 셈 칸을 0 으로 되돌린다 (다음 실행).
extern "C" __global__ void __launch_bounds__(256, MINB) mlp_all(const i64* __restrict__ jobs, const int* __restrict__ tiles,
                                                          int* cnt, int ncnt) {
    extern __shared__ __align__(16) unsigned char smem[];      // As[NS][BM * AP] 다음 Bs[NS][128 * AP] (동적)
    __half (*As)[BM * AP] = reinterpret_cast<__half (*)[BM * AP]>(smem);
    __half (*Bs)[128 * AP] = reinterpret_cast<__half (*)[128 * AP]>(smem + NS * BM * AP * 2);
    const int* T = tiles + (i64)blockIdx.x * TF;
    const int job = T[0], mt = T[1], nt = T[2], wi = T[3], need = T[4], si = T[5];
    if (wi >= 0) {
        if (threadIdx.x == 0)
            while (ld_acq(cnt + wi) < need) __nanosleep(32);
        __syncthreads();
    }
    const i64* J = jobs + (i64)job * NF;
    const float** xrs = reinterpret_cast<const float**>(smem + NS * (BM + 128) * AP * 2);   // 첫 층 행 주소 BM 개
    if (J[11] & 8) tile<32>(J, mt, nt, As, Bs, xrs);
    else tile<128>(J, mt, nt, As, Bs, xrs);
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        if (si >= 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" :: "l"(cnt + si) : "memory");
        if (atomicAdd(cnt + ncnt, 1) == (int)gridDim.x - 1) {      // 마지막 블록 -- 다른 블록은 모두 셈을 마쳤다
            for (int i = 0; i <= ncnt; i++) cnt[i] = 0;
        }
    }
}

"""

_K: dict = {}


#: cp.async 단 수 · SM 마다 블록 -- 블록 2 개 (레지스터 128, 넘침 없음) 가 한 타일의 머리 · 꼬리 (첫 단 읽기, bias · tanh ·
#: 쓰기 · 셈 칸) 를 다른 타일의 mma 와 겹친다.  smem 은 SM 마다 100 KB 라 단 2 개 (블록 42 KB) 까지.
NSTAGE, MINB = 2, 2
SMEM = NSTAGE * (BM + 128) * 40 * 2 + BM * 8     # 동적 smem (As · Bs, 행 폭 AP 40 half) + 첫 층 행 주소


def _kernel():
    if not _K:
        k = nvrtc.load(_SRC, "mlp_all", ["-std=c++17", f"-DNS={NSTAGE}", f"-DMINB={MINB}", *_inc()])
        k.set_shared_memory_config(SMEM)
        _K["all"] = k
    return _K["all"]


def _inc() -> list[str]:
    """cuda_fp16.h 위치 -- 설치된 툴킷 include."""
    import glob
    import os
    cands = []
    for root in (os.environ.get("CUDA_PATH", ""), r"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/*"):
        cands += glob.glob(os.path.join(root, "include", "cuda_fp16.h")) if root else []
    if not cands:
        raise RuntimeError("cuda_fp16.h 를 못 찾았다 (CUDA 툴킷 include)")
    return [f"-I{os.path.dirname(sorted(cands)[-1])}"]


def _fbits(x: float) -> int:
    return struct.unpack("<i", struct.pack("<f", float(x)))[0]


def _up(x: int, m: int) -> int:
    return -(-int(x) // m) * m


class Net:
    """망 하나 (층 목록).  `StackedActor` 의 j 번째 망에서 fp16 가중치 `[N 올림][K 올림 32]` 를 만든다."""

    def __init__(self, sa, j: int, device):
        if getattr(sa, "lnw", None) is not None:
            raise NotImplementedError("LayerNorm · SiLU 몸통 (판 12) 은 텐서 코어 커널이 없다 -- `VAL_MLP=torch` 경로로 (val_kernel 이 고른다)")
        self.Ws, self.bs, self.Ns, self.Ks = [], [], [], []
        nl = len(sa.W)
        for i, (W, b) in enumerate(zip(sa.W, sa.b)):
            w = W[j].t().contiguous()                        # (out, in)
            n, k = w.shape
            buf = torch.zeros(_up(n, BN_O if i == nl - 1 else BN_H), _up(k, BK), dtype=torch.float16, device=device)
            buf[:n, :k] = w.to(device, torch.float16)
            self.Ws.append(buf)
            self.bs.append(b[j].reshape(-1).to(device, torch.float32).contiguous())
            self.Ns.append(n)
            self.Ks.append(k)
        self.res = bool(sa.res)
        self.cont = getattr(sa, "log_std", None) is not None
        self.shift = self.scale = None
        self.clip = 0.0
        if sa.shift is not None:
            self.shift = sa.shift[j].reshape(-1).to(device, torch.float32).contiguous()
            self.scale = sa.scale[j].reshape(-1).to(device, torch.float32).contiguous()
            self.clip = float(sa.clip)
        if self.Ns[-1] > BN_O:
            raise ValueError(f"행동 칸 {self.Ns[-1]} > {BN_O}")
        if self.res and any(self.Ns[i] != self.Ns[i - 1] for i in range(1, nl - 1)):
            raise ValueError("잔차 층 폭이 다르다")

    def load_from(self, sa, j: int) -> None:
        """같은 모양 무게를 제자리로 (회차마다 개체 무게)."""
        for i, (W, b) in enumerate(zip(sa.W, sa.b)):
            w = W[j].t()
            n, k = w.shape
            self.Ws[i][:n, :k].copy_(w.to(torch.float16))
            self.bs[i].copy_(b[j].reshape(-1))
        if self.shift is not None:
            self.shift.copy_(sa.shift[j].reshape(-1))
            self.scale.copy_(sa.scale[j].reshape(-1))


class ShareNet(Net):
    """교수님 공유 정책 (`share_rival.ShareActor`, linear · relu 몸통) 을 같은 묶음 커널로.  이산 머리의 9 칸 ->
    리그 격자 칸 (`_map`) 은 작업마다 격자표를 따로 줘서 (`table`) 같은 자리에서 푼다."""

    def __init__(self, sa, device, table: torch.Tensor):
        lin = [(w, b) for kind, w, b, _a in sa.layers if kind == "linear"]
        acts = [kind for kind, _w, _b, _a in sa.layers if kind != "linear"]
        if set(acts) != {"relu"} or len(acts) != len(lin) - 1:
            raise ValueError(f"공유 정책 층 {sa.layers}")
        self.Ws, self.bs, self.Ns, self.Ks = [], [], [], []
        for i, (w, b) in enumerate(lin):
            n, k = w.shape
            buf = torch.zeros(_up(n, BN_O if i == len(lin) - 1 else BN_H), _up(k, BK), dtype=torch.float16, device=device)
            buf[:n, :k] = w.to(device, torch.float16)
            self.Ws.append(buf)
            self.bs.append(b.reshape(-1).to(device, torch.float32).contiguous())
            self.Ns.append(n)
            self.Ks.append(k)
        self.res, self.relu = False, True
        self.cont = bool(sa.continuous)
        self.shift = self.scale = None
        self.clip = 0.0
        self.table = None
        if not self.cont:
            tab = table if sa._map is None else table[sa._map]
            self.table = tab.to(device, torch.float32).contiguous()


class MLPBatch:
    """망 묶음 전체.  `add(net, x, ldx, M, ...)` 로 (망, 입력 행) 을 등록하고 `build()` 뒤 `run()` (그래프 안)."""

    def __init__(self, device, table: torch.Tensor, noop: int, cont_scale=(30.0, 20.0)):
        self.device = torch.device(device)
        self.table = table.to(self.device, torch.float32).contiguous()
        self.noop = int(noop)
        self.cs = cont_scale
        self.items = []
        self.slots = MINB * torch.cuda.get_device_properties(self.device).multi_processor_count   # 블록 자리

    def add(self, net: Net, x: torch.Tensor, ldx: int, M: int, *, xmap=None, mode: int, oidx, od=None, omap=None):
        """`x` = 입력 첫 행 주소를 가진 텐서 (fp32), 행 r 은 `x + (xmap[r] 또는 r) * ldx`.
        mode 0 = 우리 (oidx[omap[r]] = 칸), 1 = 이산 상대 (oidx[r] · od[r]).  연속 망은 저절로 2."""
        if x.dtype != torch.float32:
            raise TypeError("입력은 fp32")
        self.items.append(dict(net=net, x=x, ldx=int(ldx), M=int(M), xmap=xmap, mode=mode, oidx=oidx, od=od,
                               omap=omap))

    def build(self) -> None:
        dev = self.device
        z16 = lambda m, n: torch.zeros(m, n, dtype=torch.float16, device=dev)  # noqa: E731
        p = lambda t: 0 if t is None else t.data_ptr()                          # noqa: E731
        for it in self.items:
            net, M = it["net"], it["M"]
            it["h16"] = [z16(M, _up(n, BK)) for n in net.Ns[:-1]]
            it["h32"] = [torch.zeros(M, n, device=dev) if net.res else None for n in net.Ns[:-1]]
        # 작업 = (망, 층) 한 줄.  타일 = (작업, 행 타일, 열 타일) 와 앞 층 셈 칸.
        rows, tl, cnt_of = [], [], {}
        for ii, it in enumerate(self.items):
            net, M = it["net"], it["M"]
            nl = len(net.Ws)
            for L in range(nl):
                last = L == nl - 1
                J = [0] * NF
                if L == 0:                          # 입력 fp32 를 바로 (flags 32)
                    J[24], J[25], J[26], J[27] = it["x"].data_ptr(), it["ldx"], p(it["xmap"]), net.Ks[0]
                    if net.shift is not None:
                        J[14], J[15], J[4] = net.shift.data_ptr(), net.scale.data_ptr(), _fbits(net.clip)
                else:
                    J[0] = it["h16"][L - 1].data_ptr()
                J[3], J[5], J[6], J[7], J[8] = M, net.Ws[L].data_ptr(), int(net.Ws[L].shape[1]),                     net.bs[L].data_ptr(), net.Ns[L]
                if not last:
                    J[9], J[10] = it["h16"][L].data_ptr(), int(it["h16"][L].shape[1])
                    J[11] = (2 if (net.res and L > 0) else 0) | (16 if getattr(net, "relu", False) else 0)
                    J[12] = p(it["h32"][L - 1]) if (net.res and L > 0) else 0
                    J[13] = p(it["h32"][L])
                else:
                    J[11] = 8
                    J[16] = 2 if net.cont else it["mode"]
                    tab = getattr(net, "table", None)
                    J[17], J[18], J[19], J[20] = it["oidx"].data_ptr(), p(it["od"]),                         (self.table if tab is None else tab).data_ptr(), p(it["omap"])
                    J[21], J[22], J[23] = _fbits(self.cs[0]), _fbits(self.cs[1]), self.noop
                if L == 0:
                    J[11] |= 32 | (4 if J[14] else 0)
                ji = len(rows)
                rows.append(J)
                bn = BN_O if last else BN_H
                nn = int(net.Ws[L].shape[0]) // bn
                for mt in range(-(-M // BM)):
                    if not last:
                        cnt_of[(ii, L, mt)] = len(cnt_of)
                    for nt in range(nn):
                        tl.append(dict(job=ji, it=ii, L=L, mt=mt, nt=nt, nn=nn,
                                       cost=int(net.Ws[L].shape[1]) * bn + _C0))
        for t in tl:
            t["wi"] = cnt_of[(t["it"], t["L"] - 1, t["mt"])] if t["L"] > 0 else -1
            t["si"] = cnt_of.get((t["it"], t["L"], t["mt"]), -1)
        need = {}
        for t in tl:
            if t["si"] >= 0:
                need[t["si"]] = t["nn"]
        for t in tl:
            t["need"] = need[t["wi"]] if t["wi"] >= 0 else 0
        order = _schedule(tl, self.slots)
        self.ncnt = len(cnt_of)
        self.cnt = torch.zeros(self.ncnt + 1, dtype=torch.int32, device=dev)
        self.jt = torch.tensor(rows, dtype=torch.int64, device=dev)
        self.tt = torch.tensor([[t["job"], t["mt"], t["nt"], t["wi"], t["need"], t["si"]] for t in order],
                               dtype=torch.int32, device=dev)
        self.ntiles = len(order)

    def run(self) -> None:
        _kernel()(grid=(self.ntiles, 1, 1), block=(256, 1, 1), args=[self.jt, self.tt, self.cnt, self.ncnt],
                  shared_mem=SMEM)


#: 타일 비용 어림 (K 올림 x 열 수) 의 고정 몫 -- 타일 하나를 띄우고 내보내는 몫
_C0 = 32 * 128


def _schedule(tl: list, slots: int) -> list:
    """타일 발사 순서 -- 목록 스케줄링 흉내 (자리 `slots` 개, 남은 사슬이 긴 타일 먼저).  나온 순서는 위상 순서라
    (앞 층이 다 끝난 뒤에야 다음 층 타일을 넣는다) 기다리는 블록은 언제나 먼저 발사된 블록을 기다린다."""
    import heapq
    rest = {}                                       # (망, 층) -> 그 층부터 끝까지 타일 비용 합 (사슬 길이)
    for t in sorted(tl, key=lambda t: -t["L"]):
        k = (t["it"], t["L"])
        if k not in rest:
            rest[k] = t["cost"] + rest.get((t["it"], t["L"] + 1), 0)
    by_wait = {}
    ready = []
    for i, t in enumerate(tl):
        if t["wi"] < 0:
            heapq.heappush(ready, (-rest[(t["it"], t["L"])], i))
        else:
            by_wait.setdefault(t["wi"], []).append(i)
    got = {}
    run = []                                        # (끝 시각, 타일)
    free = [0.0] * slots
    heapq.heapify(free)
    order, now = [], 0.0
    while len(order) < len(tl):
        now = max(now, heapq.heappop(free))
        while True:
            while run and run[0][0] <= now:
                _e, i = heapq.heappop(run)
                si = tl[i]["si"]
                if si >= 0:
                    got[si] = got.get(si, 0) + 1
                    if got[si] == tl[i]["nn"]:
                        for j in by_wait.pop(si, []):
                            heapq.heappush(ready, (-rest[(tl[j]["it"], tl[j]["L"])], j))
            if ready:
                break
            now = run[0][0]
        _p, i = heapq.heappop(ready)
        order.append(tl[i])
        heapq.heappush(run, (now + tl[i]["cost"], i))
        heapq.heappush(free, now + tl[i]["cost"])
    return order
