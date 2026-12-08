"""`val_cuda` 의 판정 커널 원본 -- 보상 플러그인의 판 끝 표시 (`small` · `flee_win`) + 리그 첫 판 장부 + 끝 거리.

검증이 읽는 것만 남긴다: 보상 값은 안 만들고, 플러그인 상태 (n, 9) 중 교전 점수 E 가 읽는 칸 (1 스텝 수 · 2 방위 · 3 회전 ·
4 추격 · 5 직전 거리 · 6 달아남 평균) 만 같은 식으로 굴린다.  상수는 지금 실은 플러그인 모듈 (`reward_t.PLUGIN`) 에서 읽어
생성한다 -- 플러그인을 고치면 커널도 따라 바뀐다 (식이 바뀌면 `python -m gpu.val_cuda` 대조가 잡는다).

    torch 판 = `plugin.terms` 의 E · judged · small · flee_win 줄 + `ValLeague.report` + `val_kernel._step` 의 rlast 줄.
"""
from __future__ import annotations

import math


def source(_f, _inv, plugin) -> str:
    from gpu import combat as C
    P = plugin
    d = dict(
        J_PI=_f(math.pi), J_2PI=_f(2.0 * math.pi), J_AT=_f(P._A_TURN), J_AP=_f(P._A_POINT), J_1AP=_f(1.0 - P._A_POINT),
        J_AR=_f(P._A_RUN), J_1AR=_f(1.0 - P._A_RUN), J_PATA=_f(P.POINT_ATA), J_TFULL=_inv(P.TURN_FULL),
        J_FAR=_f(P.ENG_FAR_M), J_SPAN=_inv(P.ENG_FAR_M - P.ENG_NEAR_M), J_PFULL=_inv(P.POINT_FULL),
        J_STR=_f(P.RUN_TURN * P.DT), J_RATA=_f(P.RUN_ATA), J_RMIN=_f(P.RUN_MIN_M), J_RFULL=_inv(P.RUN_FULL),
        J_FT=_inv(C.FT), J_AREF=_f(C.ALT_REF_FT), J_ABAND=_f(C.ALT_BAND_FT), J_HASBAND=int(bool(C.ALT_BAND_FT)),
        J_MARGIN=_f(P.MARGIN), J_FLEE=_f(P.FLEE_WIN_AT), J_KILL=int(C.KILL), J_DIED=int(C.DIED),
    )
    return "".join(f"#define {k} ({v})\n" for k, v in d.items()) + BODY


BODY = r"""
// 판 i 의 판정 (물리 · 교전 뒤, 판 하나 = 스레드 하나 -- `val_cuda.post_at` 이 부른다).  s = 이번 스텝 끝 상태 한 줄 (18 칸, 리셋 없는
// 검증이라 리셋 뒤 상태와 같다), h0 · h1 = 끝 체력, o = 판 끝 (0 = 진행 중), r · ata = 좌석 0 교전 기하, st = 플러그인 상태 (n,9),
// res int8 · fin · alive bool · rlast float (n,), small · flee (n,) bool
__device__ __forceinline__ void judge_at(int i, const float* s, float h0, float h1, long long o, float r, float ata,
                                         float* st, bool* small_o, bool* flee_o, signed char* res, bool* fin, bool* alive,
                                         float* rlast) {
    float* q = st + (long long)i * 9;
    float hd = atan2f(s[6], s[7]);
    float seen = q[1] >= 1.0f ? 1.0f : 0.0f;
    float d_hd = fabsf(rem_(hd - q[2] + J_PI, J_2PI) - J_PI) * seen;
    float theta = q[3] * J_AT + d_hd;
    float point = q[4] * J_AP + J_1AP * (ata < J_PATA ? 1.0f : 0.0f);
    float e_turn = cl(theta * J_TFULL, 0.0f, 1.0f);
    float e_prox = cl((J_FAR - r) * J_SPAN, 0.0f, 1.0f);
    float e_point = cl(point * J_PFULL, 0.0f, 1.0f);
    float e_circle = e_turn * e_prox;
    float engaged = e_circle > e_point ? e_circle : e_point;
    bool opening = (r > q[5]) && (q[1] >= 1.0f);
    bool straight = d_hd < J_STR;
    float running = ((ata > J_RATA) && (r > J_RMIN) && opening && straight) ? 1.0f : 0.0f;
    float run_avg = q[6] * J_AR + J_1AR * running;
    engaged = engaged * (1.0f - cl(run_avg * J_RFULL, 0.0f, 1.0f));
    bool judged = ((o == J_KILL) || (o == J_DIED)) && (h0 > 0.0f) && (h1 > 0.0f);
    if (J_HASBAND) {
        judged = judged && (fabsf(s[2] * J_FT - J_AREF) <= J_ABAND) && (fabsf(s[11] * J_FT - J_AREF) <= J_ABAND);
    }
    bool small = judged && (fabsf(h0 - h1) <= J_MARGIN);
    bool flee = judged && !small && (o == J_KILL) && ((1.0f - engaged) >= J_FLEE);
    small_o[i] = small; flee_o[i] = flee;
    // 상태 (플러그인 `terms` 의 제자리 갱신 + `prime(mask=done)` 의 곱 keep)
    bool dn = o != 0;
    float keep = dn ? 0.0f : 1.0f;
    q[5] = r * keep; q[6] = run_avg * keep; q[2] = hd * keep; q[3] = theta * keep; q[4] = point * keep;
    q[1] = (q[1] + 1.0f) * keep;
    for (int k : {0, 7, 8}) q[k] = q[k] * keep;          // 검증이 안 읽는 칸 -- 판 끝 0 만 맞춘다
    // 리그 첫 판 장부 (`ValLeague.report`)
    bool kill = o == J_KILL, died = o == J_DIED;
    bool win = kill && !small && !flee, loss = died && !small;
    signed char code = win ? 1 : (loss ? 3 : 2);
    bool f0 = fin[i];
    if (dn && !f0) { res[i] = code; alive[i] = (h0 > 0.0f) && (h1 > 0.0f); }
    bool f1 = f0 || dn;
    fin[i] = f1;
    // 끝 거리 (`val_kernel._step`): 리셋 뒤 상태
    float dx = s[0] - s[9], dy = s[1] - s[10];
    if (!f1) rlast[i] = sqrtf(dx * dx + dy * dy);
}
"""
