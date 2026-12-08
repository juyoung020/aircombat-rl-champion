// 교전 재생 -- 기록된 궤적을 three.js 로 되돌려 본다.
//
// 좌표는 한 곳에서만 바꾼다.  기록은 위치가 ENU(동/북/상), 각도가 NED 라디안이다
// (student/CLAUDE.md "프레임이 섞여 있다").  각도까지 같이 뒤집으면 조용히 틀린다.
//     three(Y 위)   x = east,  y = up,  z = -north
// 기수벡터는 환경 총구선을 그대로 쓴다 -- ENU 로 (sin psi, cos psi, sin theta),
// cos(theta) 가 없는 것이 맞다 (aircombat_gym/wvr/engagement.py:131).

import {cursorInfo, iterOfStep, outName} from "/app.js";   // 학습 탭이 고른 이터레이션과 종료
                                        // 사유 표기 (순환이지만 app.js 는 진입
                                        // 모듈이라 이미 평가가 끝났다)

const VENDOR = "/vendor/three.module.min.js";
const CDN = "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.min.js";

const GROUND = 20000 * 0.3048;      // 교전 고도.  바다를 이만큼 아래에 깐다
const ALT_OVER_SEA = 500;
const TRAIL_S = 10;
const CAM_KEYS = ["map", "own", "opp", "mid"];   // 단축키 1~4
const $ = id => document.getElementById(id);

let THREE = null;
let W = {cone_deg: 30, r_min: 150, r_max: 1500, track_lock: 1.0};
const S = {run: null, id: null, data: null, list: [], i: 0, playing: true,
           speed: 8, cam: "map", ready: false, zoom: 1, az: 0, el: 0.93,
           fOutcome: "", fOpp: "", fNear: false,
           //: 이 실행에 판 기록이 아예 없나 (`refreshList`).  궤적 목록의 `?` 가
           //: "잘렸다" 인지 "원래 없다" 인지를 가르는 데 쓴다.
           noEpLog: false};   // az/el 은 맵 고정 시점의 각도
const V = {};                            // three 객체들 + 자주 읽는 DOM

export async function open(run) {
  if (!run) return;
  if (!THREE) {
    try {
      THREE = await import(VENDOR);
    } catch {
      try {
        THREE = await import(CDN);
      } catch {
        $("scene").innerHTML =
          '<p style="padding:16px">three.js 없음 — ' +
          '<code>python student/viewer/fetch_vendor.py</code> 를 한 번 실행한다.</p>';
        return;
      }
    }
  }
  if (!S.ready) { initScene(); bind(); S.ready = true; }
  // 🔴 **실행이 바뀌면 화면부터 비운다** (2026-09-19).  전에는 목록을 새로 받는
  // 동안, 그리고 새 실행에 궤적이 하나도 없으면 **영영**, 앞 실행의 기체·궤적·
  // WEZ 가 그대로 떠 있었다 -- `tick` 이 `S.data` 가 없으면 `render` 앞에서
  // 돌아가므로 마지막으로 그린 그림이 캔버스에 남는다.  그러면 실행을 골라도
  // "replay 탭이 안 따라온다" 로 보인다 (실측: 착취자를 고른 뒤에도 Main 의
  // 기체 두 대가 그대로 있었다).  **보이는 것과 고른 것이 어긋나면 안 된다.**
  if (S.run !== run) {
    S.run = run;
    S.id = null;
    S.fOutcome = "";
    S.fOpp = "";
    clearStage(`${run} 불러오는 중 …`);
  }
  setRunTag(run);
  try {
    const meta = await (await fetch(`/api/meta?run=${encodeURIComponent(run)}`)).json();
    RUNMETA = meta.meta || {};                          // 행동 칸 표시 (`act`) 가 이 실행의 출력층을 읽는다
    if (meta.meta && meta.meta.wez) {
      W = meta.meta.wez;                                  // 상수는 기록에서 읽는다
      rebuildCones();
      V.hudBuilt = false;          // 조준 막대의 잠금선도 track_lock 에 달려 있다
    }
  } catch { /* 기본값으로 간다 */ }
  await refreshList();
}

/** 학습 탭의 시점 커서가 움직였다 -- 목록을 다시 거른다 ("near this iteration"). */
export function rescan() {
  if (S.run && S.ready) refreshList();
}

// ---------------------------------------------------------------- 목록과 필터

/** 궤적 파일에는 상대 키가 없다.  판 기록(`/api/episodes`)의 `replay` 칸으로
 *  이어 붙여야 결과·상대·보상으로 거를 수 있다. */
async function refreshList() {
  const q = `run=${encodeURIComponent(S.run)}`;
  const [rep, eps] = await Promise.all([
    fetch(`/api/replays?${q}`).then(r => r.json()).catch(() => ({replays: []})),
    fetch(`/api/episodes?${q}`).then(r => r.json()).catch(() => ({rows: []})),
  ]);
  const byFile = new Map();
  for (const r of eps.rows) if (r.replay) byFile.set(r.replay, r);
  // 🔴 **"창 밖" 과 "판 기록 자체가 없다" 는 다른 말이다** (2026-09-19).
  // 앞엣말은 "서버 상한에서 잘렸다" 는 뜻이라 상한을 올리면 나오지만, 뒤엣것은
  // 그 실행이 판 기록을 아예 안 남긴다는 뜻이다 (실험 실행은 규약상 선택이다).
  // 실측: `labs` 실행의 궤적이 전부 `?(out of window)` 로 떴는데 잘린 것은 없었다.
  S.noEpLog = !(eps.rows || []).length;
  // 🔴 step 을 롤아웃 크기로 **나누면 안 된다** -- 롤아웃은 실행 도중 바뀌고
  // run.json 에는 지금 값만 있다.  진행 기록에서 찾는다 (`app.iterOfStep`).
  // 실측: 이 목록이 "iteration 261" 이라고 적던 판의 진짜 이터는 359 였다.
  S.list = (rep.replays || []).map(r => {
    // 🔴 **서버가 메타를 같이 실어 보낼 수도 있다** (2026-09-19).  착취자 실행이
    // 그렇다: 그 궤적의 판 기록은 `runs/<Main>/exp_<성향>/` 에 따로 있고,
    // 서버가 같은 폴더의 줄을 붙여 보낸다.  여기서는 **있으면 그것을 쓴다**.
    // Main 경로는 예전 그대로 `/api/episodes` 로 이어 붙인다.
    const inline = r.opp_key !== undefined || r.reward !== undefined;
    const e = inline ? r : (byFile.get(r.id) || {});
    // 🔴 판 기록 줄을 못 찾았다.  그 궤적은 상대·결과·이터를 못 붙인다.
    // 서버가 판 기록을 상한에서 잘랐으면 **그것이 이유**다 (아래 `replay-note`).
    return {...r, outcome: judged(r.outcome, e.own_health, e.opp_health, e.t, e.min_alt_ft, e.max_alt_ft), raw_outcome: r.outcome,
            noMeta: !inline && !byFile.has(r.id),
            opp: e.opp_key || e.opponent || "?", t: e.t, reward: e.reward,
            won: e.won, min_range: e.min_range, wez_time: e.wez_time,
            // 판 동안 내 최저 고도 [ft] (2026-11-19, 판 기록에 새로 남는 값 -- 옛 판엔 없다)
            min_alt: e.min_alt_ft ?? null,
            // 11-26: 최고 고도 · 평균 고도 · 최대 선회율 · 사격 시간 (새 판에만)
            max_alt: e.max_alt_ft ?? null, mean_alt: e.mean_alt_ft ?? null,
            max_turn: e.max_turn_dps ?? null, wez: e.wez_time ?? null,
            // 궤적 줄기가 **좌석마다 하나**로 늘면서 어느 환경의 판인지가 의미를
            // 갖게 됐다.  파일 이름의 `worker` 는 러너 번호(늘 0)라 못 쓴다 --
            // 판 기록 줄의 `env` 가 진짜 환경 번호다.
            env: e.env ?? null,
            // 12-02 출발 종류 (서버가 첫 프레임으로 가름 -- `server._start_kind`)
            start: r.start || e.start || "",
            iter: e.step ? iterOfStep(S.run, e.step) : null};
  });

  // 🔴 **말없이 잘린 자리.**  `/api/episodes` 는 최근 `server.MAX_ROWS` 줄만
  // 넘기는데 궤적은 그보다 오래 남는다 -- 그 창 밖의 궤적은 붙일 판 기록이 없어
  // 목록에 상대가 `?` 로 뜨고 iteration 도 없다.  전에는 화면이 아무 말도 안 해서
  // "기록이 깨졌나" 로 읽혔다 (실측: 상한 5,000 일 때 390 개 중 43 개가 `?`).
  const note = $("replay-note");
  if (note) {
    const lost = S.list.filter(r => r.noMeta).length;
    const on = !!eps.truncated && lost > 0;
    note.hidden = !on;
    if (on) {
      const html = `<b class="bad">✂</b> <code>episodes_*.jsonl</code> · 전체 ` +
        `${(+eps.total || 0).toLocaleString()} 줄 중 최근 ` +
        `<b>${(+eps.cap || 0).toLocaleString()}</b> 줄 — 재생 <b>${lost}</b> 개가 ` +
        `창 밖 (상대 <code>?</code> · 이터 없음)`;
      if (note.dataset.sig !== html) { note.dataset.sig = html; note.innerHTML = html; }
    }
  }

  // 값은 파일 이름에 박힌 열거값 그대로 두고 **보이는 글자만** 우리말로 바꾼다
  fillFilter("f-outcome", S.list.map(r => r.outcome || "?"), "fOutcome",
             "결과 전체", outName);
  fillFilter("f-opp", S.list.map(r => r.opp), "fOpp", "상대 전체", v => globalThis.expName(v));
  fillFilter("f-start", S.list.map(r => r.start || "?"), "fStart", "출발 전체", v => START_KO[v] || v);

  const shown = filtered();
  const sel = $("replay-list");
  const sig = shown.map(r => r.id).join("|");
  if (sel.dataset.sig !== sig) {
    sel.dataset.sig = sig;
    sel.innerHTML = shown.map(r => `<option value="${r.id}">${label(r)}</option>`).join("");
  }
  // 서버가 "왜 없는지"(`why`)를 보내 주면 그것을 그대로 쓴다 -- 착취자 실행처럼
  // 궤적이 **영영** 안 쌓이는 자리에서 "끝나면 쌓입니다" 는 거짓말이다.
  if (!shown.length) return noData(rep.replays && rep.replays.length
    ? `맞는 재생 없음 — ${whyEmpty()}`
    : rep.why ? `재생 없음 — ${rep.why}`
    : "아직 재생 없음");

  if (S.id && shown.some(r => r.id === S.id)) {
    sel.value = S.id;                       // 탭을 다시 열어도 보던 판을 유지한다
    if (!S.data) load(S.id);
  } else {
    load(shown[0].id);
  }
}

// 파일 이름의 번호는 ep_2_00000_kill.json 처럼 0 을 채워 놓았다 -- 표시는 숫자로
const epNo = v => (v === undefined || v === null || v === "" ? "?" : String(+v));

const stamp = ms => {
  const d = new Date(ms * 1000), p = n => String(n).padStart(2, "0");
  return `${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
};

// 언제 남은 판인지가 먼저 온다 -- 목록이 최신순이라 날짜가 앞에 있어야 읽힌다.
/** 출발 종류 이름 (12-02 사용자 "꼬리 잡기 판 같은 게 구분이 안 돼 보기 힘들다") -- 학습 출발 `gpu/combat._spawn_from` 배치 */
const START_KO = {
  abeam: "나란히", abeam_sw: "나란히 바꿈", chase: "추격 (우리가 쫓음)", chase_sw: "추격 바꿈 (우리가 쫓김)", headon: "정면",
  board: "바둑판", "?": "모름",
};
const label = r => `${stamp(r.mtime)} · ${outName(r.outcome)}` +
  (r.start ? ` · [${START_KO[r.start] || r.start}]` : "") +
  (r.env === null || r.env === undefined ? "" : ` · 환경 ${r.env}`) +
  ` · 판 ${epNo(r.ep)} · ${globalThis.expName(r.opp)}` +
  (r.noMeta ? (S.noEpLog ? "(판 기록 없음)" : "(창 밖)") : "") +
  (r.iter ? ` · 이터 ${Math.ceil(r.iter)}` : "") +
  (r.t ? ` · ${r.t.toFixed(0)}s` : "") +
  (r.min_alt ? ` · 최저 ${Math.round(r.min_alt - 20000)} ft${r.min_alt < DIVE_FT ? " ▼" : ""}` : "") +
  (r.max_alt ? ` · 최고 +${Math.round(r.max_alt - 20000)} ft${r.max_alt > 20300 ? " ▲" : ""}` : "") +
  (S.fView === "turn" && has(r.max_turn) ? ` · 선회 ${r.max_turn.toFixed(1)} 도/초` : "") +
  (S.fView === "wez" && has(r.wez) ? ` · 사격 ${r.wez.toFixed(1)} 초` : "") +
  (S.fView === "close" && has(r.min_range) ? ` · 최소 거리 ${Math.round(r.min_range)} m` : "") +
  ((S.fView === "rew_hi" || S.fView === "rew_lo") && has(r.reward) ? ` · 리턴 ${r.reward.toFixed(2)}` : "") +
  ` · ${(r.size / 1024).toFixed(0)} KB`;
/** 판정 결과 이름 (2026-11-19, 사용자 "여기도 판정승이 되게").  환경은 120 초 시간초과를 체력 많은 쪽 격추(kill) ·
 *  적은 쪽 피격(died) 으로 바꿔 남기므로, 둘 다 체력이 남은 kill · died 는 판정승 · 판정패로, 남은 시간초과(체력 같음)는 무로 보인다.
 *  체력을 모르는 판(판 기록 없음)은 원래 이름 그대로. */
function judged(o, own, opp, t, minAlt, maxAlt) {
  if (own === undefined || opp === undefined || own === null || opp === null) return o;
  // 11-29 사용자 ("10 초도 안 지났는데 판정승"): 둘 다 살아 끝났는데 120 초 전이면 체력 판정이 아니라 **고도 실격**이다.
  // 12-02: 새 대회 규칙에서는 **도주 30 초** 패도 그렇게 끝난다 (학습 엔진은 학습자 도주를 매번 그 순간 패) -- 학습자 고도가 판 내내
  // 띠 안 (19,050 ~ 20,950 ft) 이었으면 도주패로 본다 (상대 고도 실격승은 kill 쪽이라 그대로 실격승)
  const early = isFinite(+t) && +t < 119;
  const inBand = has(minAlt) && has(maxAlt) && minAlt >= 19050 && maxAlt <= 20950;
  if (o === "kill" && own > 0 && opp > 0) return early ? "dqwin" : "dwin";
  if (o === "died" && own > 0 && opp > 0) return early ? (inBand ? "fled" : "dqloss") : "dloss";
  if (o === "timeout") return "draw";
  return o;
}

// 300 ft 넘게 내려간 판 (고도 띠 20,000 +- 1,000 ft, 그림자 다이브 · 위협 회피 하강)
const DIVE_FT = 19700;

const NEAR = 2;                          // "이 시점 근처" 는 +-2 이터레이션

// 보기 (11-26 사용자 "최고로 내려간 판만, 최고로 올라간 판만, 필터 알아서") -- [값, 이름, 거르기, 정렬 키 (큰 것 먼저)]
const has = v => v !== null && v !== undefined && isFinite(v);
const VIEWS = [
  ["", "전체 (최신순)", null, null],
  // 11-26 사용자: 상승 · 하강은 순서대로 (가장 높이 / 가장 낮게 간 판이 맨 위)
  ["climb", "상승한 판 (높이 올라간 순)", r => has(r.max_alt), r => r.max_alt],
  ["dive", "하강한 판 (낮게 내려간 순)", r => has(r.min_alt), r => -r.min_alt],
  ["turn", "선회율 큰 판", r => has(r.max_turn), r => r.max_turn],
  ["wez", "사격 시간 많은 판", r => has(r.wez), r => r.wez],
  ["close", "가장 가까이 붙은 판", r => has(r.min_range) && r.min_range > 0, r => -r.min_range],
  ["long", "오래 싸운 판", r => has(r.t), r => r.t],
  ["short", "빨리 끝난 판", r => has(r.t), r => -r.t],
  ["rew_hi", "리턴 높은 판", r => has(r.reward), r => r.reward],
  ["rew_lo", "리턴 낮은 판", r => has(r.reward), r => -r.reward],
];

function filtered() {
  const ci = cursorInfo();
  const v = VIEWS.find(x => x[0] === (S.fView || "")) || VIEWS[0];
  let out = S.list.filter(r =>
    (!S.fOutcome || (r.outcome || "?") === S.fOutcome) &&
    (!S.fOpp || r.opp === S.fOpp) &&
    (!S.fStart || (r.start || "?") === S.fStart) &&
    (!v[2] || v[2](r)) &&
    (!S.fNear || r.iter === null || Math.abs(Math.ceil(r.iter) - ci.iter) <= NEAR));
  if (v[3]) out = out.slice().sort((a, b) => v[3](b) - v[3](a));
  return out;
}

/** 값이 그대로면 <option> 을 다시 만들지 않는다 (고른 값이 튄다).
 *  `show` 는 값 -> 보이는 글자.  값 자체는 거르기에 쓰므로 바꾸지 않는다. */
function fillFilter(id, values, key, allLabel, show = v => v) {
  const sel = $(id);
  const opts = [...new Set(values)].sort();
  const sig = opts.join("|");
  if (sel.dataset.sig !== sig) {
    sel.dataset.sig = sig;
    sel.innerHTML = `<option value="">${allLabel}</option>` +
      opts.map(v => `<option value="${v}">${show(v)}</option>`).join("");
  }
  if (S[key] && !opts.includes(S[key])) S[key] = "";
  sel.value = S[key];
}

/** 왜 하나도 안 걸렸는지.  "조건을 푸세요" 만 적으면 **어느 조건이** 걸렀는지
 *  알 수 없다 -- 특히 "near this iteration" 은 창이 ±2 라 거의 늘 비는데, 그
 *  사실이 화면에 없으면 배선이 끊긴 것처럼 보인다 (실제로 그렇게 읽혔다). */
function whyEmpty() {
  const bits = [];
  if (S.fOutcome) bits.push(`결과=${outName(S.fOutcome)}`);
  if (S.fOpp) bits.push(`상대=${S.fOpp}`);
  if (S.fNear) {
    const it = cursorInfo().iter;
    // 🔴 **다른 조건을 통과한 것 중에서** 가장 가까운 것을 찾는다.  전에는 목록
    // 전체에서 찾아서, `opponent=self@441` 이 걸려 있는데도 "가장 가까운 궤적은
    // iteration 4600" 이라고 적었다 -- 그 이터에 `self@441` 궤적은 하나도 없다.
    // 조건을 하나 풀면 바로 나올 것처럼 읽히는 거짓 안내였다.
    const pool = S.list.filter(r =>
      (!S.fOutcome || (r.outcome || "?") === S.fOutcome) &&
      (!S.fOpp || r.opp === S.fOpp));
    const got = pool.map(r => r.iter).filter(v => v !== null && isFinite(v));
    const near = got.length
      ? got.reduce((a, v) => (Math.abs(v - it) < Math.abs(a - it) ? v : a))
      : null;
    bits.push(`이터 ${it} ±${NEAR} 근처` +
      (near === null ? " (다른 조건을 통과한 재생 없음)"
        : ` (가장 가까운 이터 ${Math.ceil(near)})`));
  }
  return bits.length ? `조건: ${bits.join(" · ")}` : "조건을 푼다";
}

/** 지금 어느 실행의 궤적인지를 재생 줄에 적는다.  **고른 것과 보이는 것이 같다**
 *  를 화면이 스스로 말해야 한다 -- 이 탭에는 실행을 고르는 자리가 없다. */
function setRunTag(run) {
  const el = $("replay-run");
  if (el && el.textContent !== (run || "-")) el.textContent = run || "-";
}

/** 🔴 **무대를 비운다.**  `tick` 은 `S.data` 가 없으면 `render` 앞에서 돌아가므로
 *  (그래야 학습 탭에 있는 동안 WebGL 이 안 돈다), 여기서 **한 번 직접 그려야**
 *  캔버스가 실제로 지워진다.  안 그러면 앞 실행의 마지막 프레임이 남는다.
 *
 *  막대(`bars`)와 타임라인도 같이 되돌린다 -- 숫자만 남아 있으면 "이 실행의
 *  체력이 100 %" 로 읽힌다. */
function clearStage(msg) {
  S.data = null;
  S.id = null;
  S.i = 0;
  V.own.visible = V.opp.visible = false;
  V.ownTrail.visible = V.oppTrail.visible = false;
  if (V.wez) V.wez.visible = false;
  if (V.wezOpp) V.wezOpp.visible = false;
  V.hudBuilt = false;
  V.h = null;
  $("hud").textContent = msg;
  $("bars").innerHTML = "";
  $("timeline").value = "0";
  const sel = $("replay-list");
  if (sel.dataset.sig !== "") { sel.dataset.sig = ""; sel.innerHTML = ""; }
  setRunTag(S.run);
  $("replay-now").textContent = S.run || "-";
  $("replay-now").className = "now";
  if (V.renderer && V.scene && V.cam) V.renderer.render(V.scene, V.cam);
}

function noData(msg) {
  clearStage(msg);
}

async function load(id) {
  const d = await (await fetch(
    `/api/replay?run=${encodeURIComponent(S.run)}&id=${encodeURIComponent(id)}`)).json();
  const c = {};
  d.cols.forEach((n, k) => c[n] = k);
  S.data = {
    meta: d.meta || {},
    dt: 0.05 * (d.stride || 1),
    f: d.frames.map(fr => ({
      t: fr[c.t],
      own: [fr[c.own_x], fr[c.own_y], fr[c.own_h]],
      opp: [fr[c.opp_x], fr[c.opp_y], fr[c.opp_h]],
      oatt: [fr[c.own_phi], fr[c.own_theta], fr[c.own_psi]],
      patt: [fr[c.opp_phi], fr[c.opp_theta], fr[c.opp_psi]],
      hp: [fr[c.own_health], fr[c.opp_health]],
      wez: [fr[c.in_wez], fr[c.opp_in_wez]],
      track: fr[c.track_time],
      // 양쪽이 그 스텝에 누른 것.  이 칸이 없는 옛 기록은 undefined 로 남는다.
      oact: c.own_a === undefined ? null : [fr[c.own_a], fr[c.own_dh], fr[c.own_dv]],
      pact: c.opp_a === undefined ? null : [fr[c.opp_a], fr[c.opp_dh], fr[c.opp_dv]],
      // 기체가 실제로 먹은 조종입력 [에일러론, 엘리베이터, 러더, 스로틀]
      octl: c.own_ail === undefined ? null
        : [fr[c.own_ail], fr[c.own_ele], fr[c.own_rud], fr[c.own_thr]],
      pctl: c.opp_ail === undefined ? null
        : [fr[c.opp_ail], fr[c.opp_ele], fr[c.opp_rud], fr[c.opp_thr]],
    })),
  };
  S.id = id;
  S.i = 0;
  S.playing = true;
  V.own.visible = V.opp.visible = true;
  setText($("play"), "멈춤");
  $("replay-list").value = id;
  showNow();
  buildHud();
  settleCam();
}

/** 지금 무엇을 보고 있는지 -- 실행 / 환경 / 에피소드 / 상대 / 종료 사유 / 리턴. */
function showNow() {
  const r = S.list.find(x => x.id === S.id) || {};
  const m = (S.data && S.data.meta) || {};
  // `worker` 는 러너 번호(늘 0)다.  환경 번호는 판 기록 줄의 `env` 에 있다 --
  // 궤적이 좌석마다 하나가 된 뒤로 그 둘이 다르다.
  const bits = [S.run, `환경 ${r.env ?? m.env ?? r.worker ?? "?"}`,
                `판 ${epNo(r.ep ?? m.ep)}`, globalThis.expName(r.opp || m.opp_key || "?"),
                outName(m.outcome ? judged(m.outcome, m.own_health, m.opp_health, m.t, m.min_alt_ft, m.max_alt_ft) : r.outcome)];
  // 12-02: 판 중간부터 녹화된 궤적 -- 첫 프레임이 0 초가 아니면 알린다 (끝 몇 초만 보고 "시작하자마자 졌다" 로 읽히지 않게)
  const f0 = S.data && S.data.frames && S.data.frames[0];
  if (f0 && f0[0] > 0.3) bits.push(`${f0[0].toFixed(1)} 초부터 녹화 (판 중간부터)`);
  if (r.start) bits.push(`출발 ${START_KO[r.start] || r.start}`);
  if (m.reward !== undefined) bits.push(`리턴 ${m.reward.toFixed(2)}`);
  const el = $("replay-now");
  el.textContent = bits.join(" · ");
  el.className = "now " + (m.won ? "win" : m.outcome === "died" ? "loss" : "");
}

// ---------------------------------------------------------------- 카메라

/** 카메라를 첫 프레임에 미리 앉힌다.  안 그러면 재생 시작 몇 초 동안 카메라가
 *  먼 초기 위치에서 날아오느라 내 기체가 화면 밖에 있다. */
function settleCam() {
  if (!S.data || !S.data.f.length || !V.cam) return;
  fitMap();
  const f = S.data.f[0];
  const own = P(f.own), opp = P(f.opp);
  if (S.cam === "map") return placeMap();
  V.camPos.copy(own).addScaledVector(nose(f.oatt), -75)
    .addScaledVector(new THREE.Vector3(0, 1, 0), 16);
  V.camAim.copy(own).lerp(opp, 0.35);
  V.cam.position.copy(V.camPos);
  V.cam.lookAt(V.camAim);
}

/** 판 전체가 들어오는 상자를 한 번 잰다.  맵 고정 시점은 이 값만 쓴다. */
function fitMap() {
  const pts = [];
  for (const f of S.data.f) { pts.push(P(f.own), P(f.opp)); }
  const c = new THREE.Vector3();
  pts.forEach(p => c.add(p));
  c.divideScalar(pts.length);
  let r = 0;
  pts.forEach(p => r = Math.max(r, p.distanceTo(c)));
  V.mapCenter = c;
  V.mapRadius = Math.max(600, r);
}

/** 맵 고정 -- 재생 내내 카메라가 움직이지 않는다.  휠로 확대/축소만 한다.
 *
 *  교전 반경이 km 단위라 카메라가 수 km 밖에 선다.  기본 안개(4~30 km)를 그대로
 *  두면 바다와 격자가 지워지고, 기체는 34 m 라 점이 된다.  둘 다 거리에 맞춘다.
 */
function placeMap() {
  if (!V.mapCenter) return;
  const r = V.mapRadius * S.zoom;
  const d = r * 2.0;
  V.cam.position.copy(V.mapCenter).add(new THREE.Vector3(
    Math.sin(S.az) * Math.cos(S.el) * d,
    Math.sin(S.el) * d,
    Math.cos(S.az) * Math.cos(S.el) * d));
  V.cam.up.set(0, 1, 0);
  V.cam.lookAt(V.mapCenter);
  V.scene.fog.near = r;
  V.scene.fog.far = r * 8;
  // 화면상 기체 길이를 교전 반경의 1/12 쯤으로.  실제 34 m 를 그대로 두면 점이 되고,
  // 너무 키우면 1 km 짜리 비행기가 된다.
  setScale(Math.min(12, Math.max(1, r / 12 / 34)));
}

function setScale(k) {
  V.own.scale.setScalar(k);
  V.opp.scale.setScalar(k);
  V.wez.scale.setScalar(1 / k);            // WEZ 는 실제 크기를 지켜야 한다
  V.wezOpp.scale.setScalar(1 / k);
}

// ---------------------------------------------------------------- 장면

function initScene() {
  const host = $("scene");
  V.scene = new THREE.Scene();
  V.scene.background = new THREE.Color(0x7fb7d7);
  V.scene.fog = new THREE.Fog(0x7fb7d7, 4000, 30000);

  V.cam = new THREE.PerspectiveCamera(60, 1, 1, 60000);
  V.cam.position.set(0, 400, 600);
  V.renderer = new THREE.WebGLRenderer({antialias: true});
  V.renderer.setPixelRatio(devicePixelRatio);
  host.appendChild(V.renderer.domElement);

  V.scene.add(new THREE.AmbientLight(0xffffff, 0.7));
  const sun = new THREE.DirectionalLight(0xffffff, 1.1);
  sun.position.set(1, 2, 1);
  V.scene.add(sun);

  const sea = new THREE.Mesh(
    new THREE.PlaneGeometry(60000, 60000),
    new THREE.MeshPhongMaterial({color: 0x0969a8, shininess: 8}));
  sea.rotation.x = -Math.PI / 2;
  V.scene.add(sea);
  const grid = new THREE.GridHelper(40000, 40, 0x2a6f9e, 0x1d5480);
  grid.position.y = 1;
  V.scene.add(grid);

  V.own = plane(0x4d8dff);
  V.opp = plane(0xff5757);
  V.scene.add(V.own, V.opp);

  V.ownTrail = trail(0x003b8e);
  V.oppTrail = trail(0x9f0d19);
  V.scene.add(V.ownTrail, V.oppTrail);

  rebuildCones();

  V.camPos = new THREE.Vector3(0, 400, 600);
  V.camAim = new THREE.Vector3();
  V.wezChk = $("show-wez");
  V.trailChk = $("show-trail");
  V.panel = $("panel-replay");

  resize();
  addEventListener("resize", resize);
  V.last = performance.now();
  requestAnimationFrame(tick);
}

/** WEZ 콘은 run.json 의 상수로 만든다.  실행을 바꾸면 상수도 바뀔 수 있으므로
 *  다시 만든다 -- 하드코딩하면 화면과 판정이 어긋난다. */
function rebuildCones() {
  if (!V.own) return;
  const k = V.own.scale.x || 1;
  if (V.wez) { V.own.remove(V.wez); V.wez.geometry.dispose(); }
  if (V.wezOpp) { V.opp.remove(V.wezOpp); V.wezOpp.geometry.dispose(); }
  V.wez = cone(0x4d8dff);
  V.own.add(V.wez);
  V.wezOpp = cone(0xff6b6b);
  V.opp.add(V.wezOpp);
  V.wez.scale.setScalar(1 / k);
  V.wezOpp.scale.setScalar(1 / k);
}

/** 저폴리 기체.  전방은 +Z. */
function plane(color) {
  const g = new THREE.Group();
  const mat = new THREE.MeshPhongMaterial({color, shininess: 40});
  const body = new THREE.ConeGeometry(7, 34, 4);
  body.rotateX(Math.PI / 2);
  g.add(new THREE.Mesh(body, mat));
  const wing = new THREE.BoxGeometry(46, 1.2, 10);
  const w = new THREE.Mesh(wing, mat);
  w.position.z = -4;
  g.add(w);
  const tail = new THREE.BoxGeometry(1.2, 11, 8);
  const t = new THREE.Mesh(tail, mat);
  t.position.set(0, 5, -14);
  g.add(t);
  return g;
}

function trail(color) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3 * 4000), 3));
  geo.setDrawRange(0, 0);
  return new THREE.Line(geo, new THREE.LineBasicMaterial({color}));
}

/** WEZ.  우리 상수로 그린다 -- 반각 30도, 150~1500 m. */
function cone(color) {
  const t = Math.tan(W.cone_deg * Math.PI / 180);
  const geo = new THREE.CylinderGeometry(W.r_max * t, W.r_min * t,
                                         W.r_max - W.r_min, 28, 1, true);
  geo.rotateX(Math.PI / 2);
  geo.translate(0, 0, (W.r_min + W.r_max) / 2);
  const m = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({
    color, transparent: true, opacity: 0.1, side: THREE.DoubleSide, depthWrite: false}));
  return m;
}

const P = ([x, y, h]) => new THREE.Vector3(x, h - GROUND + ALT_OVER_SEA, -y);

/** 환경 총구선을 three 축으로.  cos(theta) 없는 것이 맞다. */
function nose([phi, theta, psi]) {
  return new THREE.Vector3(Math.sin(psi), Math.sin(theta), -Math.cos(psi)).normalize();
}

function place(obj, pos, att) {
  obj.position.copy(P(pos));
  const fwd = nose(att);
  const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), fwd);
  q.multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), -att[0]));
  obj.quaternion.copy(q);
  return fwd;
}

function setTrail(line, frames, i, key) {
  const back = Math.max(0, i - Math.round(TRAIL_S / S.data.dt));
  const arr = line.geometry.attributes.position.array;
  let n = 0;
  for (let k = back; k <= i && n < 4000; k++, n++) {
    const p = P(frames[k][key]);
    arr[n * 3] = p.x; arr[n * 3 + 1] = p.y; arr[n * 3 + 2] = p.z;
  }
  line.geometry.setDrawRange(0, n);
  line.geometry.attributes.position.needsUpdate = true;
}

// ---------------------------------------------------------------- 재생 루프

function tick(now) {
  requestAnimationFrame(tick);
  const dt = Math.min(0.1, (now - V.last) / 1000);
  V.last = now;
  // 학습 탭에 있는 동안은 WebGL 을 돌리지 않는다.  재생 위치도 그대로 멈춰 있다가
  // 돌아오면 보던 자리에서 이어진다.
  if (!V.panel.classList.contains("on")) return;
  if (!S.data || !S.data.f.length) return;

  if (S.playing) {
    S.i += S.speed * dt / S.data.dt;
    if (S.i >= S.data.f.length - 1) S.i = 0;      // 자동 반복 -- 멈추지 않는다
  }
  const i = Math.max(0, Math.round(S.i));
  const f = S.data.f[i];

  const fwd = place(V.own, f.own, f.oatt);
  place(V.opp, f.opp, f.patt);
  setTrail(V.ownTrail, S.data.f, i, "own");
  setTrail(V.oppTrail, S.data.f, i, "opp");
  V.wez.visible = V.wezChk.checked;
  V.wezOpp.visible = V.wezChk.checked;
  V.ownTrail.visible = V.oppTrail.visible = V.trailChk.checked;
  V.wez.material.opacity = f.wez[0] ? 0.3 : 0.08;
  V.wezOpp.material.opacity = f.wez[1] ? 0.3 : 0.08;

  camera(dt, f, fwd);
  hud(f, i);
  $("timeline").value = String(i / Math.max(1, S.data.f.length - 1));
  V.renderer.render(V.scene, V.cam);
}

/** 따라다니는 시점들.  위치·시선을 지수감쇠로 따라가게 해 급기동에서
 *  카메라가 한 박자 뒤처졌다 따라붙는다. */
function camera(dt, f, fwd) {
  const own = P(f.own), opp = P(f.opp);
  if (S.cam === "map") return;            // 고정 -- 기체만 움직인다
  if (S.cam === "own" || S.cam === "opp") {
    const a = S.cam === "own" ? own : opp, b = S.cam === "own" ? opp : own;
    const back = a.clone().sub(b).normalize().multiplyScalar(90);
    V.camPos.lerp(a.clone().add(back).setY(a.y + 30), 1 - Math.exp(-dt / 0.3));
    V.camAim.lerp(b, 1 - Math.exp(-dt / 0.3));
    V.cam.up.set(0, 1, 0);
  } else {
    const mid = own.clone().lerp(opp, 0.5);
    const r = Math.max(400, own.distanceTo(opp));
    V.camPos.lerp(mid.clone().add(new THREE.Vector3(r * 0.9, r * 0.6, r * 0.9)),
                  1 - Math.exp(-dt / 0.4));
    V.camAim.lerp(mid, 1 - Math.exp(-dt / 0.4));
    V.cam.up.set(0, 1, 0);
  }
  V.cam.position.copy(V.camPos);
  V.cam.lookAt(V.camAim);
}

// ---------------------------------------------------------------- HUD

/** HUD 뼈대는 판을 열 때 한 번만 짓는다.  매 프레임 innerHTML 을 다시 쓰면
 *  60 Hz 로 DOM 을 통째로 갈아엎는 셈이다 -- 이제 숫자와 막대 길이만 바꾼다. */
function buildHud() {
  if (V.hudBuilt) return;
  const lockMax = (W.track_lock || 1) * 2;      // 잠금선이 막대 한가운데 오게
  $("hud").innerHTML = `
    <div class="hg"><b>t</b><span class="v" id="h-t">-</span></div>
    <div class="hg"><b>거리</b><span class="v" id="h-r">-</span></div>
    <div class="hg" title="접근률: + 멀어짐 · - 붙음">
      <b>접근률</b><span class="v" id="h-cl">-</span></div>
    <div class="hg" title="ATA — Antenna Train Angle, 내 기수와 상대 쪽 시선 사이 각">
      <b>ATA</b><span class="v" id="h-ata">-</span></div>
    <div class="hg"><b>나</b><span class="v" id="h-own">-</span></div>
    <div class="hg"><b>상대</b><span class="v" id="h-opp">-</span></div>
    <div class="hg" title="실제 수평 선회율 (진행 방향 변화, + 오른쪽).  수평 선회 한계는 교전 속도에서 약 13~14 °/s -- 넘으면 내려가며 도는 슬라이스">
      <b>선회율</b><span class="v" id="h-tr">-</span></div>
    <div class="hg lamps" title="WEZ — Weapon Engagement Zone">
      <span class="lamp" id="h-l0"><i></i>내 WEZ</span>
      <span class="lamp" id="h-l1"><i></i>상대 WEZ</span>
    </div>
    <div class="hg" title="정책 행동 — [기수 델타, 속도 델타, 고도] 와 Discrete(9) 인덱스">
      <b>내 행동</b><span class="v act" id="h-a0">-</span></div>
    <div class="hg"><b>상대 행동</b><span class="v act" id="h-a1">-</span></div>
    <div class="hg" title="오토파일럿 조종면 [에일러론, 엘리베이터, 러더, 스로틀]">
      <b>내 ap_cmd</b><span class="v act" id="h-c0">-</span></div>
    <div class="hg"><b>상대 ap_cmd</b><span class="v act" id="h-c1">-</span></div>`;

  // 막대 셋은 화면 아래 한 줄로 뺀다 -- HUD 안에 있으면 장면을 가리고, 셋 다
  // "지금 얼마나 차 있나" 라 나란히 놓아야 읽힌다.
  $("bars").innerHTML = `
    <span class="bg"><b>track_time</b>
      <span class="bar lock"><i id="h-lock"></i><u style="left:${100 / lockMax * (W.track_lock || 1)}%"></u></span>
      <span class="v" id="h-lockv">0.0s</span></span>
    <span class="bg"><b>내 체력</b><span class="bar"><i id="h-hp0"></i></span>
      <span class="v" id="h-hp0v">-</span></span>
    <span class="bg"><b>상대 체력</b><span class="bar"><i id="h-hp1"></i></span>
      <span class="v" id="h-hp1v">-</span></span>`;
  V.h = {};
  for (const k of ["t", "r", "cl", "ata", "own", "opp", "tr", "l0", "l1", "a0", "a1", "c0", "c1",
                   "lock", "lockv", "hp0", "hp0v", "hp1", "hp1v"]) {
    V.h[k] = $(`h-${k}`);
  }
  V.lockMax = lockMax;
  V.hudBuilt = true;
}

const setText = (el, v) => { const s = String(v); if (el.textContent !== s) el.textContent = s; };
const setW = (el, p) => { const s = `${(100 * Math.max(0, Math.min(1, p))).toFixed(1)}%`;
                          if (el.style.width !== s) el.style.width = s; };
const setCls = (el, c) => { if (el.className !== c) el.className = c; };

/** 대지속도 -- 궤적에는 속도가 없으므로 위치를 중앙차분한다 (dt = 0.05 x stride). */
/** 실제 수평 선회율 [°/s] -- 앞뒤 두 구간의 진행 방위 차 (학습 기록 `max_turn_dps` 와 같은 뜻, + 오른쪽). */
function turnAt(i, key) {
  const f = S.data.f;
  const a = Math.max(0, i - 1), b = Math.min(f.length - 1, i + 1);
  if (b - a < 2) return 0;
  const p = f[a][key], q = f[i][key], r = f[b][key];
  const h1 = Math.atan2(q[0] - p[0], q[1] - p[1]), h2 = Math.atan2(r[0] - q[0], r[1] - q[1]);
  const d = ((h2 - h1 + 3 * Math.PI) % (2 * Math.PI)) - Math.PI;
  return d * 180 / Math.PI / S.data.dt;
}

function speedAt(i, key) {
  const f = S.data.f;
  const a = Math.max(0, i - 1), b = Math.min(f.length - 1, i + 1);
  if (b === a) return 0;
  const p = f[a][key], q = f[b][key];
  return Math.hypot(q[0] - p[0], q[1] - p[1], q[2] - p[2]) / ((b - a) * S.data.dt);
}

/** 누른 것 한 줄.  `[인덱스] 기수 +30° 속도 0kt`.
 *
 *  행동은 **목표의 델타**고 0 은 목표를 동결한다 (`core/aircraft.py:61-72`) --
 *  그래서 "0" 이 "아무것도 안 함" 이 아니라 "지금 목표를 유지" 라는 뜻이다.
 *  기록에 이 칸이 없는 옛 재생과 스크립트 봇 상대는 `-` 다. */
/** 기체가 실제로 먹은 조종면 명령 `[에일러론, 엘리베이터, 러더, 스로틀]`.
 *
 *  **정책이 내는 값이 아니다.**  정책은 기수·속도 목표의 델타 둘만 내고, 이 넷은
 *  오토파일럿이 그 목표를 좇아 만든다 (`core/aircraft.py:88-96`).
 *  앞의 셋은 -1~1, 스로틀은 0~1.  GPU 경로에서는
 *  `combat_plant.FullDynamics.ap_cmd` 가 그대로 여기 들어온다.
 *  이 칸이 없는 옛 궤적과 `ap_cmd` 가 없는 간이 동역학은 `-` 다. */
function ctl(c) {
  if (!c || c[0] === null || c[0] === undefined) return "-".padStart(25);
  // 폭을 고정한다 -- HUD 는 flex-wrap 이라 한 칸이 길어지면 줄 전체가 다시 흐른다.
  const f = v => ((v >= 0 ? " " : "") + v.toFixed(2)).padStart(5);
  return `[${f(c[0])},${f(c[1])},${f(c[2])},${f(c[3])}]`;
}

/** 이 실행의 출력층 이름 -- `run.json` 의 `action_mode` · `action_n` (11-30 착취자 출력층 실험: 4 · 18 · 33 · 1,089 칸 · 연속). */
let RUNMETA = {};
function headName() {
  const m = RUNMETA || {};
  if (m.action_mode === "continuous" || /->\s*2(\s|$)/.test(String(m.policy || "").split("  ")[0] || "")) return "연속";
  if (m.action_mode === "factor" && m.action_factor) return `기수${m.action_factor[0]}×속도${m.action_factor[1]} 분리`;
  return m.action_n ? `${Number(m.action_n).toLocaleString()}칸` : "격자";
}

function act(a, own = true) {
  if (!a || a[0] === null || a[0] === undefined) return "-".padStart(19);
  // 채널은 [기수, 속도, 고도] 셋이고 고도는 이 태스크에서 닫혀 있어 늘 0 이다
  // (`CircularTargetEnv.channels = (HEADING, SPEED)`).  끝의 `#` 은 Discrete(9) 인덱스.
  // 자리수를 맞춰 폭을 고정한다 -- 안 그러면 값이 바뀔 때마다 HUD 가 흔들린다.
  // 연속 행동 (인덱스 -1, 2026-11-20) -- 기수 · 속도 델타를 실수 그대로
  // 잘게 자른 격자 · 연속 실행 (인덱스 -1) -- 기수 · 속도 델타를 실수 그대로, 끝에 내 출력층 이름 (상대는 델타만)
  if (a[0] < 0) {
    const sc = v => ((v >= 0 ? "+" : "") + Number(v).toFixed(1)).padStart(6);
    return `[${sc(a[1])}°,${sc(a[2])}kt]` + (own ? ` ${headName()}` : "");
  }
  const sg = v => ((v > 0 ? "+" : "") + v).padStart(3);
  return `[${sg(a[1])},${sg(a[2])},  0]  #${a[0]}`;
}

function hud(f, i) {
  const H = V.h;
  if (!H) return;
  const d = [f.opp[0] - f.own[0], f.opp[1] - f.own[1], f.opp[2] - f.own[2]];
  const r = Math.hypot(...d);
  const prev = S.data.f[Math.max(0, i - 1)];
  const pr = Math.hypot(prev.opp[0] - prev.own[0], prev.opp[1] - prev.own[1],
                        prev.opp[2] - prev.own[2]);
  const rate = (r - pr) / S.data.dt;        // + 면 벌어지는 중, - 면 붙는 중
  // ATA -- 환경 총구선과 시선 사이 각
  const n = [Math.sin(f.oatt[2]), Math.cos(f.oatt[2]), Math.sin(f.oatt[1])];
  const nn = Math.hypot(...n);
  const ata = Math.acos(Math.max(-1, Math.min(1,
    (d[0] * n[0] + d[1] * n[1] + d[2] * n[2]) / (r * nn)))) * 180 / Math.PI;

  const total = S.data.meta.t || S.data.f[S.data.f.length - 1].t;
  setText(H.t, `${f.t.toFixed(1)} / ${total.toFixed(1)} s`);
  setText(H.r, `${r.toFixed(0)} m`);
  setText(H.cl, `${rate >= 0 ? "+" : ""}${rate.toFixed(0)} m/s`);
  setCls(H.cl, "v " + (rate < -5 ? "hot" : rate > 5 ? "danger" : "cold"));
  setText(H.ata, `${ata.toFixed(1)}°`);
  setCls(H.ata, "v " + (ata <= (W.cone_deg || 30) ? "hot" : "cold"));
  // 고도는 ft 와 기준 20,000 ft 에서의 차로 (고도 띠 +-1,000 ft 를 바로 읽게)
  const altTxt = z => { const ft = z / 0.3048, dd = Math.round(ft - 20000);
    return `${Math.round(ft).toLocaleString()} ft (${dd >= 0 ? "+" : ""}${dd})`; };
  setText(H.own, `${speedAt(i, "own").toFixed(0)} m/s · ${altTxt(f.own[2])}`);
  setText(H.opp, `${speedAt(i, "opp").toFixed(0)} m/s · ${altTxt(f.opp[2])}`);

  const tw = v => `${v >= 0 ? "+" : ""}${v.toFixed(1)}`;
  const t0 = turnAt(i, "own"), t1 = turnAt(i, "opp");
  setText(H.tr, `나 ${tw(t0)} · 상대 ${tw(t1)} °/s`);
  setCls(H.tr, "v " + (Math.abs(t0) > 13.7 ? "hot" : "cold"));

  setCls(H.l0, "lamp" + (f.wez[0] ? " on" : ""));
  setCls(H.l1, "lamp danger" + (f.wez[1] ? " on" : ""));

  setText(H.a0, act(f.oact));
  setText(H.a1, act(f.pact, false));
  setText(H.c0, ctl(f.octl));
  setText(H.c1, ctl(f.pctl));

  const locked = f.track >= (W.track_lock || 1);
  setW(H.lock, f.track / V.lockMax);
  setCls(H.lock, locked ? "lock-on" : "");
  setText(H.lockv, `${f.track.toFixed(1)}s`);
  setCls(H.lockv, "v " + (locked ? "hot" : "cold"));

  for (const k of [0, 1]) {
    const v = f.hp[k];
    setW(H[`hp${k}`], v);
    setCls(H[`hp${k}`], v > .6 ? "" : v > .25 ? "warn" : "low");
    setText(H[`hp${k}v`], `${(100 * v).toFixed(0)}%`);
  }
}

// ---------------------------------------------------------------- 조작

/** 맵 고정 시점의 마우스 조작.  좌드래그 회전, 우드래그(또는 Shift) 이동, 휠 확대.
 *  따라다니는 시점들은 카메라가 스스로 움직이므로 손대지 않는다. */
function bindMouse() {
  const host = $("scene");
  let drag = null;

  host.addEventListener("contextmenu", e => e.preventDefault());
  host.addEventListener("wheel", e => {
    if (S.cam !== "map") return;
    e.preventDefault();
    S.zoom = Math.min(4, Math.max(0.1, S.zoom * (e.deltaY > 0 ? 1.12 : 0.89)));
    placeMap();
  }, {passive: false});

  host.addEventListener("pointerdown", e => {
    if (S.cam !== "map") return;
    drag = {x: e.clientX, y: e.clientY,
            pan: e.button === 1 || e.button === 2 || e.shiftKey};
    host.setPointerCapture(e.pointerId);
  });
  host.addEventListener("pointermove", e => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    drag.x = e.clientX;
    drag.y = e.clientY;
    if (drag.pan) {
      const k = V.mapRadius * S.zoom * 2 / Math.max(1, host.clientHeight);
      const right = new THREE.Vector3().setFromMatrixColumn(V.cam.matrix, 0);
      const up = new THREE.Vector3().setFromMatrixColumn(V.cam.matrix, 1);
      V.mapCenter.addScaledVector(right, -dx * k).addScaledVector(up, -dy * k);
    } else {
      S.az -= dx * 0.005;
      S.el = Math.min(1.5, Math.max(0.06, S.el + dy * 0.005));
    }
    placeMap();
  });
  const stop_ = () => { drag = null; };
  host.addEventListener("pointerup", stop_);
  host.addEventListener("pointercancel", stop_);
}

function stop() {
  S.playing = false;
  setText($("play"), "재생");
}

function toggle() {
  if (!S.data) return;
  // 끝까지 간 뒤 다시 누르면 처음부터
  if (!S.playing && S.i >= S.data.f.length - 1) S.i = 0;
  S.playing = !S.playing;
  setText($("play"), S.playing ? "멈춤" : "재생");
}

function step(n) {
  if (!S.data) return;
  S.i = Math.max(0, Math.min(S.data.f.length - 1, Math.round(S.i) + n));
  stop();
}

function pickCam(name) {
  const b = document.querySelector(`.cam[data-cam="${name}"]`);
  if (b) b.click();
}

function bind() {
  $("replay-list").onchange = e => load(e.target.value);
  $("f-outcome").onchange = e => { S.fOutcome = e.target.value; S.id = null; refreshList(); };
  $("f-start").onchange = e => { S.fStart = e.target.value; S.id = null; refreshList(); };
  const fv = $("f-view");
  if (fv) {
    fv.innerHTML = VIEWS.map(v => `<option value="${v[0]}">${v[1]}</option>`).join("");
    fv.onchange = e => { S.fView = e.target.value; S.id = null; refreshList(); };
  }
  $("f-opp").onchange = e => { S.fOpp = e.target.value; S.id = null; refreshList(); };
  $("f-near").onchange = e => { S.fNear = e.target.checked; S.id = null; refreshList(); };
  $("play").onclick = e => { e.currentTarget.blur(); toggle(); };
  $("reload").onclick = async e => {
    e.currentTarget.blur();
    // 보던 판을 놓아 줘야 `refreshList` 가 목록 맨 앞(=가장 최근)을 튼다.
    // 그냥 목록만 새로 받으면 학습이 새 판을 쌓아도 화면은 옛 판에 머문다.
    S.id = null;
    S.data = null;
    await refreshList();
  };
  $("speed").oninput = e => {
    S.speed = +e.target.value;
    setText($("speed-label"), `${S.speed.toFixed(1)}x`);
  };
  $("timeline").oninput = e => {
    if (!S.data) return;
    S.i = +e.target.value * (S.data.f.length - 1);
    stop();
  };
  document.querySelectorAll(".cam").forEach(b => b.onclick = () => {
    b.blur();
    document.querySelectorAll(".cam").forEach(x => x.classList.toggle("on", x === b));
    S.cam = b.dataset.cam;
    if (S.cam === "map") {
      placeMap();
    } else {                                // 따라다니는 시점은 실제 크기로 되돌린다
      setScale(1);
      V.scene.fog.near = 4000;
      V.scene.fog.far = 30000;
    }
  });

  // 단축키.  입력칸에 포커스가 있으면 그쪽에 양보한다.
  addEventListener("keydown", e => {
    if (!$("panel-replay").classList.contains("on")) return;
    if (e.ctrlKey || e.altKey || e.metaKey) return;
    const tag = (e.target.tagName || "").toLowerCase();
    if (tag === "input" || tag === "select" || tag === "textarea") return;
    const k = e.key;
    if (k === " " || k === "Spacebar") { e.preventDefault(); toggle(); }
    else if (k === "ArrowRight") { e.preventDefault(); step(e.shiftKey ? 10 : 1); }
    else if (k === "ArrowLeft") { e.preventDefault(); step(e.shiftKey ? -10 : -1); }
    else if (k === "Home") { e.preventDefault(); S.i = 0; stop(); }
    else if (k === "End" && S.data) { e.preventDefault(); S.i = S.data.f.length - 1; stop(); }
    else if (k >= "1" && k <= "4") { e.preventDefault(); pickCam(CAM_KEYS[+k - 1]); }
  });

  bindMouse();
}

function resize() {
  const host = $("scene");
  V.renderer.setSize(host.clientWidth, host.clientHeight);
  V.cam.aspect = host.clientWidth / Math.max(1, host.clientHeight);
  V.cam.updateProjectionMatrix();
}
