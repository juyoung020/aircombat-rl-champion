// 학습 뷰어 -- 기록 파일을 읽어 카드 / 곡선 / 상대풀 전적을 그린다.
// 차트 라이브러리는 쓰지 않는다.  아래 CHARTS 배열 하나가 화면을 정한다.
//
// 3 초마다 폴링하지만 DOM 을 다시 만들지는 않는다.  카드·범례·표의 뼈대는 한 번만
// 짓고 이후에는 바뀐 글자만 갈아끼운다 (`setText`, `syncTable`).  캔버스는 내용이
// 달라졌을 때만 다시 그린다 (`S.sig`).
//
// 실행은 **클릭 한 개로 하나만** 고른다 (2026-09-18).  전에는 체크박스로 여러 개를
// 겹쳐 봤는데 지금 보고 있는 것이 무엇인지 한눈에 안 들어왔다.  겹쳐 그리는 코드는
// 지우지 않았다 -- `S.sel` 은 그대로 집합이고 `active()` 도 여러 개를 다룬다.
// 달라진 것은 고르는 방법뿐이라, A/B 비교가 다시 필요하면 `pick()` 에서 집합에
// 더하기만 하면 된다.  겹칠 때는 색이 "실행"을, 선 모양이 "계열"을 뜻한다.
// **전적 표와 재생 탭은 기준 실행 하나만** 다룬다.
//
// 목록에는 **Main 과 착취자 셋**이 같이 뜬다.  착취자는 폴더가 따로 없고 Main 과
// 한 프로세스에서 도는데, 서버가 `progress_exp_<성향>.json` 을 보고 가상 실행으로
// 끼워 준다 (`viewer/server.py` 의 `EXP_TAG`).  이름은 `<Main>-exploiter-<성향>`.

/** 종료 사유의 화면 표기.  **기록 값 그대로** 쓴다 -- `episodes_*.jsonl` 의
 *  `outcome` 과 `progress.json` 의 `rollout/<이것>_rate` 가 같은 낱말이라,
 *  화면과 기록을 대조할 때 옮겨 적을 것이 없다.  뜻은 툴팁(`OUT_KO`)에 붙인다.
 *  범례·필터·재생 머리줄이 **같은 표를 쓴다** (한 곳만 바꾸면 화면끼리 어긋난다).
 *
 *  🔴 뒤의 셋은 **`progress.json` 에만 있다** (`rollout/dwin_rate` ...).
 *  `episodes_*.jsonl` 의 `outcome` 은 환경 판정 그대로라 여전히 네 낱말뿐이고
 *  (`gpu/combat.py` 의 `OUTCOME_NAMES`), 재생 탭 필터도 그 넷만 본다.
 *  판정 분할은 우리가 체력차로 한 번 더 가른 **지표**이지 환경의 판정이 아니다. */
export const OUT = {kill: "격추", died: "피격", timeout: "시간초과",
                    mutual: "동시 격추",
                    dwin: "판정승", dloss: "판정패", draw: "무",
                    dqwin: "실격승", dqloss: "실격패", fled: "도주패"};
/** 툴팁용 뜻풀이.  **이름표(`OUT` 의 값)로 찾는다** -- `legendHtml` 이 범례
 *  글자를 그대로 키로 쓰기 때문이다 (앞의 넷은 키와 이름표가 같아서 지금까지
 *  구분이 안 보였다). */
export const OUT_KO = {
  [OUT.kill]: "학습자가 상대를 격추", [OUT.died]: "학습자가 격추당함",
  [OUT.timeout]: "시간 제한 도달", [OUT.mutual]: "둘 다 격추",
  [OUT.dwin]: "시간초과, 학습자 체력이 0.02 넘게 앞섬",
  [OUT.dloss]: "시간초과, 학습자 체력이 0.02 넘게 뒤짐",
  [OUT.dqwin]: "상대가 고도 띠 (20,000 +- 1,000 ft) 를 벗어나 실격",
  [OUT.dqloss]: "학습자가 고도 띠를 벗어나 실격",
  [OUT.fled]: "학습자가 30 초 도주 (3 km 넘게 · 벌어지며 · 상대가 뒤에서 겨눔) -- 새 대회 규칙, 학습에서는 매번 그 순간 패",
  [OUT.draw]: "시간초과, 체력 차 0.02 이내 — 판정 불가",
};
export const outName = v => OUT[v] || v || "?";

// src "ep" = 에피소드 기록, "up" = SB3 이터레이션 로그.  두 기록은 누적 타임스텝
// 이라는 같은 축 위에 얹힌다 (`xOf`).
//   - 에피소드 행의 step = 환경이 센 스텝 x 환경 수 = 학습기 누적 타임스텝
//   - 이터레이션 행은 time/total_timesteps
// t = 제목, u = y 축 단위, u2 = 보조(오른쪽) y 축 단위.
// ref = 기준선.  숫자를 박지 않는다 -- `k` 는 /api/meta 의 wez 상수를,
//       `m` 은 run.json 최상위 설정값을 읽는다 (`tf` 로 부호를 뒤집을 수 있다).
//       그 값이 없는 옛 실행에서는 **선을 안 긋고** 칸 아래에 없다고 적는다.
// kind "rate" = 최근 win 에피소드 비율
//
// **이름 규칙** (화면 전체가 같은 규칙을 쓴다):
//   * 지표 이름이 곧 개념어인 것은 살린다 -- `approx_kl`, `entropy_loss`,
//     `explained_variance`, `value_loss`, `PPO`, `GAE`, `iteration`, `fps`.
//     풀어 쓰면 오히려 무엇을 보는지가 흐려진다.
//   * 제목이 **SB3 로그 키**인 칸(`rollout/...`, `train/...`, `time/...`)은 키를
//     그대로 둔다 -- `progress.json` 과 텐서보드에 그 이름으로 남아 있어, 화면과
//     기록을 맞춰 볼 때 그 이름이 있어야 한다.
//   * **에피소드 기록(`episodes_*.jsonl`)의 칸 이름**은 우리말로 바꾼다
//     (`t_kill` -> 격추까지, `wez_time` -> WEZ 체류 ...).  저장소 안에서만 통하는
//     이름이고, 표 머리줄의 `title` 에 원래 칸 이름을 달아 두었다.
//   * 항공·공중전 표준 용어는 살리고 처음 나오는 자리에 한 줄 설명을 붙인다
//     (WEZ, ATA).
// `g` = 칸 묶음 머리말.  **묶음 순서가 곧 보는 순서**다:
//   교전 결과 -> 학습 건강 -> 속도 -> 잘린 표본.
// 위 두 묶음이 "잘 되고 있나 / 고장났나" 에 답하고, 아래 묶음은 참고다.
const CHARTS = [
  // ---- 교전 결과.  **모집단**(progress.json)으로만 그린다 ----------------
  // 🔴 결과 비율은 **진행 기록(progress.json)** 으로 그린다.  에피소드 기록으로
  // 세면 틀린다 -- 그 파일은 이터레이션당 `--ep-per-iter` 줄로 잘리는데, 에피소드가
  // 동기화돼 있어 **시간초과는 한 이터레이션에 몰려 오고 격추는 흩어져 온다.**
  // 몰려 온 쪽만 잘리므로 짧은 에피소드(격추)가 통째로 과대표집된다.
  // 실측(2026-09-17, iteration 63~83): 진짜 격추가 1/1,026 = 0.1 % 인데
  // 에피소드 기록으로 세면 8/15 = **53 %** 였다.
  // 🔴 **여섯 줄이다** (2026-09-18).  `timeout` 한 칸을 체력차로 갈랐다 --
  // `gpu/league.py` 의 `DECISION_EDGE`(0.02) 보다 앞서면 판정승, 뒤지면 판정패,
  // 그 안이면 무승부다.  이유: 보상(`reward_t.terminal`)은 시간초과를 체력차로
  // 값 매기는데 화면은 그것을 통째로 한 줄로 뭉개고 있었다 -- 정책이 판정으로
  // 이기는지 지는지 볼 방법이 없었다.  합이 곧 옛 `timeout` 이다.
  //
  // 줄 순서는 **좋은 것에서 나쁜 것으로**다 (kill +1 / 판정승 +0.4 / 무 0 /
  // 판정패 -0.4 / 피격 -0.5).  동시격추는 그 눈금 밖이라 끝에 둔다.
  //
  // 색은 **여섯 색상(hue)이 다 다르다**: 초록 kill · 청록 판정승 · 회색 무 ·
  // 보라 판정패 · 빨강 피격 · 노랑 동시격추.  🔴 판정패를 분홍(`#f472b6`)으로
  // 뒀더니 옆의 빨강(`died #f87171`)과 선이 겹치는 구간에서 구분이 안 됐다
  // (실측 `g8split`, 두 EMA 선이 붙어 올라가는 구간).  뜻이 이웃한 두 계열
  // (판정패 / 피격)일수록 색은 멀어야 한다.
  {g: "교전 결과 — progress.json · 전체 판",
   t: "결과 비율", u: "비율", src: "up",
   s: [
    {k: "rollout/win_rate", l: OUT.kill, c: "#4ade80"},
    {k: "rollout/dwin_rate", l: OUT.dwin, c: "#22d3ee"},
    {k: "rollout/draw_rate", l: OUT.draw, c: "#8b95a3"},
    {k: "rollout/dloss_rate", l: OUT.dloss, c: "#c084fc"},
    {k: "rollout/died_rate", l: OUT.died, c: "#f87171"},
    {k: "rollout/mutual_rate", l: OUT.mutual, c: "#fbbf24"},
    // 🔴 **옛 실행을 위한 자리.**  2026-09-18 앞의 기록에는 가른 셋이 없고
    // 뭉친 이 키만 있다 -- 그때는 이 줄을 그려야 시간초과가 화면에서 사라지지
    // 않는다.  가른 셋이 있는 기록에서는 **같은 판을 두 번 그리는 셈**이라
    // 접는다 (`split` -> `upSeries`).
    {k: "rollout/timeout_rate", l: OUT.timeout, c: "#8b95a3",
     split: ["rollout/dwin_rate", "rollout/dloss_rate", "rollout/draw_rate"]}]},

  // 🔴 **이 칸만 제목이 사람 말로 시작한다.  그 예외 자체가 정보다.**
  //
  // 다른 칸의 제목은 전부 날 키다 (`train/approx_kl`, `train/explained_variance`
  // ...).
  // 그 키들은 **이름이 맞아서** 그대로 두는 것이고, 이 칸은 **이름이 틀려서**
  // 바꾼다: 한 스텝의 `r_t` 가 reward 이고 한 판의 합 `G = Σ r_t` 가 return 인데
  // (Sutton & Barto), 우리가 찍는 값은 `gpu/vec.py` 의 `self.ep_ret += rew` --
  // 판 전체의 합이므로 **return** 이다.  SB3 가 키를 `ep_rew_mean` 으로 잘못
  // 지었고 업계가 그대로 물려받았을 뿐이다.  키는 `progress.json` · 텐서보드에
  // 그 이름으로 남아 있어 **grep 으로 찾을 수 있는 이름**이라 지우지 않고
  // 제목에 출처로 같이 둔다.  왜 이 칸만 다른지는 칸 아래 `note` 가 적는다.
  {t: "리턴", u: "리턴", src: "up",
   tip: "rollout/ep_rew_mean — SB3 키 이름은 reward 지만 값은 " +
     "할인 없는 판 리턴이다 (판마다 Σ reward; gpu/vec.py ep_ret += rew)",
   s: [{k: "rollout/ep_rew_mean", l: "리턴"}]},

  // 판 길이는 "교전이 일어나고 있나" 의 대리 지표다 -- `t_max x 결정 주기` 에
  // 붙어 있으면 전부 시간초과라는 뜻이라 그 선을 같이 긋는다.
  {t: "판 길이", u: "스텝", src: "up",
   tip: "rollout/ep_len_mean",
   ref: [{f: m => (m.t_max || 0) * (m.decision_hz || 0), need: "t_max·decision_hz",
          c: "#f87171", l: v => `시간초과 상한 ${Math.round(v).toLocaleString()}`}],
   s: [{k: "rollout/ep_len_mean", l: "판 길이"}]},

  // ---- 고도 · 선회 (2026-11-19, 사용자 "최저 고도 · 최대 선회율도 찍히게") ------------------
  // 판마다 내 최저 고도와 실제 최대 선회율(속도 방위각 변화).  판 기록 표본(--log-envs)에서 나온 값이다.
  // 고도 띠는 20,000 +- 1,000 ft -- 19,000 ft 아래로 내려가면 실격이라 그 선을 같이 긋는다.
  {g: "고도 · 선회 — 판 기록 표본",
   // 11-26 사용자: 20,000 ft 를 0 으로 놓고 내려간 만큼 · 올라간 만큼 (실격선 -1,000 / +1,000)
   t: "최저 고도 (20,000 ft 기준)", u: "ft", src: "up",
   tip: "rollout/min_alt_ft_mean (판 평균) · rollout/min_alt_ft_low (이터에서 가장 낮은 판) -- 20,000 ft 를 뺀 값",
   ref: [{y: -1000, c: "#f87171", l: () => "-1,000 ft = 19,000 ft (실격)"}],
   s: [{k: "rollout/min_alt_ft_mean", off: 20000, l: "판 평균 최저", c: "#60a5fa"},
       {k: "rollout/min_alt_ft_low", off: 20000, l: "가장 낮은 판", c: "#f59e0b"}]},
  {t: "최고 고도 (20,000 ft 기준)", u: "ft", src: "up",
   tip: "rollout/max_alt_ft_mean (판 평균) · rollout/max_alt_ft_high (이터에서 가장 높이 올라간 판) -- 20,000 ft 를 뺀 값",
   ref: [{y: 1000, c: "#f87171", l: () => "+1,000 ft = 21,000 ft (실격)"}],
   s: [{k: "rollout/max_alt_ft_mean", off: 20000, l: "판 평균 최고", c: "#f472b6"},
       {k: "rollout/max_alt_ft_high", off: 20000, l: "가장 높이 올라간 판", c: "#a78bfa"}]},
  {t: "고도 (20,000 ft 기준)", u: "ft", src: "up",
   tip: "rollout/mean_alt_ft -- 판 동안 내 평균 고도에서 20,000 ft 를 뺀 값",
   ref: [{y: 0, c: "#94a3b8", l: () => "20,000 ft"}],
   s: [{k: "rollout/mean_alt_ft", off: 20000, l: "판 평균 고도", c: "#4ade80"}]},
  {t: "최대 선회율", u: "deg/s", src: "up",
   tip: "rollout/max_turn_dps_mean (판 평균) · rollout/max_turn_dps_high (이터에서 가장 큰 판) -- 실제로 돈 선회율",
   s: [{k: "rollout/max_turn_dps_mean", l: "판 평균 최대 선회율", c: "#4ade80"},
       {k: "rollout/max_turn_dps_high", l: "가장 크게 돈 판", c: "#c084fc"}]},

  // ---- 학습 건강 --------------------------------------------------------
  // **절대 눈금을 같이 긋는다.**  "엔트로피 1.4" 만으로는 판단이 안 된다 --
  // 행동이 9 개면 균등분포가 ln 9 = 2.197 이고, 그 대비 몇 %인지가 탐색량이다.
  // (SB3 의 `entropy_loss` 는 **-엔트로피**라 여기서는 `entropy_true` 를 쓴다.)
  {g: "학습 건강 — train/*",
   t: "정책 엔트로피", u: "nat", src: "up",
   tip: "train/entropy_true — SB3 는 train/entropy_loss 를 음의 엔트로피로 남긴다; " +
     "이 계열은 엔트로피 그 자체",
   ref: [{f: m => Math.log(actionsOf(m) || 0), need: "행동 수",
          c: "#4ade80", l: v => `균등 ln${Math.round(Math.exp(v))} = ${v.toFixed(3)}`},
         {m: "ent_target", c: "#8b95a3", l: v => `ent_target ${v.toFixed(2)}`}],
   s: [{k: "train/entropy_true", l: "엔트로피", c: "#60a5fa"}]},

  // `target_kl` 은 PPO 의 조기중단 문턱 (`my_network._PPO`).  기준선 값은 반드시
  // run.json 에서 읽는다 -- 전에 0.02 로 박혀 있었고 진짜 값은 0.03 이었다.
  {t: "KL 발산", u: "KL", src: "up",
   tip: "train/approx_kl — PPO 조기중단 문턱은 run.json target_kl",
   ref: [{m: "target_kl", c: "#fbbf24", l: v => `target_kl ${v}`},
         // 배울 것이 없어진 구간의 문턱.  EV 와 짝으로 봐야 뜻이 있다.
         {y: 0.001, c: "#f87171", l: () => "0.001 정체 하한"}],
   s: [{k: "train/approx_kl", l: "KL", c: "#fbbf24"}]},

  {t: "크리틱 예측률 (explained variance)", u: "EV", u2: "value loss", src: "up",
   tip: "train/explained_variance (왼쪽) -- 크리틱이 실제로 돌려받은 값을 얼마나 맞추나 (1 = 완벽, 0 = 평균만 맞춤) · train/value_loss (오른쪽)",
   ref: [{y: 1, l: () => "1 완벽", c: "#4ade80"},
         {y: 0.99, l: () => "0.99 포화", c: "#f87171"}],
   s: [
    {k: "train/explained_variance", l: "크리틱 예측률", c: "#4ade80"},
    {k: "train/value_loss", l: "value loss (오른쪽)", c: "#f87171", ax: 2}]},

  // 제어기가 제어기인지 본다.  범위 끝에 붙어 있으면 목표에 못 닿고 있다는 뜻이다.
  {t: "엔트로피 계수", u: "계수", src: "up",
   tip: "train/ent_coef — 제어기 출력, run.json ent_coef_range 로 묶임",
   ref: [{f: m => (m.ent_coef_range || [])[0], need: "ent_coef_range",
          c: "#f87171", l: v => `하한 ${v}`},
         {f: m => (m.ent_coef_range || [])[1], need: "ent_coef_range",
          c: "#f87171", l: v => `상한 ${v}`}],
   s: [{k: "train/ent_coef", l: "ent_coef", c: "#a78bfa"}]},

  // ---- 속도 -------------------------------------------------------------
  {g: "속도", t: "초당 스텝", u: "스텝/s", src: "up",
   tip: "time/fps", s: [{k: "time/fps", l: "스텝/s"}]},

  // ---- 잘린 표본.  모집단에 없는 칸만 여기 남긴다 -----------------------
  // WEZ = Weapon Engagement Zone (사격 가능 영역).  반각 30도, 150~1,500 m.
  // ATA = Antenna Train Angle (내 기수와 상대 방위의 각도) -- 재생 탭 HUD 에 나온다.
  {g: "판 기록 — episodes_*.jsonl · 이터당 상한",
   t: "최소 거리 ⚠", u: "m", src: "ep", tip: "episodes_*.jsonl min_range",
   // 스폰 간격은 "두 기체가 서로 안 만난다" 의 절대 눈금이다 -- 최근접이 스폰
   // 간격에 붙어 있으면 접근 자체를 안 한 것이다 (실측 609.7 vs 스폰 609.6).
   ref: [{m: "separation_m", c: "#a78bfa", l: v => `스폰 간격 ${v.toFixed(1)}`},
         {k: "r_min", l: v => `WEZ r_min ${v.toFixed(0)}`, c: "#f87171"},
         {k: "r_max", l: v => `WEZ r_max ${v.toFixed(0)}`, c: "#fbbf24"}],
   s: [{f: r => r.min_range, l: "최소 거리"}]},

  {t: "WEZ 체류 ⚠", u: "s", src: "ep",
   tip: "episodes_*.jsonl wez_time — Weapon Engagement Zone 안에 있던 초",
   s: [{f: r => r.wez_time, l: "WEZ 체류"}]},

  {t: "최장 추적 ⚠", u: "s", src: "ep",
   tip: "episodes_*.jsonl longest_track",
   ref: [{k: "track_lock", l: v => `track_lock ${v.toFixed(1)}`, c: "#fbbf24"}],
   s: [{f: r => r.longest_track, l: "최장 추적", c: "#60a5fa"}]},

  {t: "격추까지 ⚠", u: "s", src: "ep",
   tip: "episodes_*.jsonl t — 격추한 판만",
   s: [{f: r => (r.won ? r.t : null), l: "격추까지"}]},

  {t: "첫 WEZ 진입 ⚠", u: "s", src: "ep",
   tip: "episodes_*.jsonl first_wez",
   s: [{f: r => r.first_wez, l: "첫 WEZ 진입"}]},

  // 판 기록에는 판정 분할이 없다 -- `outcome` 은 환경 판정 그대로 네 낱말이다.
  // (위 모집단 칸과 이름을 맞춰 두되 줄 수가 다른 이유가 이것이다.)
  {t: "결과 비율 ⚠ 표본", u: "비율 · 최근 50 판",
   tip: "episodes_*.jsonl outcome — 위 모집단 rollout/*_rate 와 다르다",
   src: "ep", kind: "rate", win: 50,
   s: [
    {f: r => r.outcome === "kill", l: OUT.kill, c: "#4ade80"},
    {f: r => r.outcome === "died", l: OUT.died, c: "#f87171"},
    {f: r => r.outcome === "timeout", l: OUT.timeout, c: "#8b95a3"},
    {f: r => r.outcome === "mutual", l: OUT.mutual, c: "#fbbf24"}]},
];

/** 행동 수.  `run.json` 의 `policy` 문자열 끝에 있다
 *  (`PPO 49x4=196->MLP[256, 256](Tanh)->9`).  없으면 0 -- 지어내지 않는다.
 *  엔트로피의 절대 눈금(`ln A`)이 여기에 달려 있다. */
function actionsOf(meta) {
  const m = /->\s*(\d+)\s*(?:$|\s)/.exec(String(meta.policy || "").split("  ")[0] || "");
  // 행동 머리 2 칸 = 연속 (기수 · 속도 가우시안) -- 균등 분포 상한 (ln A) 이 없다
  return m && +m[1] !== 2 ? +m[1] : 0;
}

// 전적 표 슬라이더가 멈추는 칸.  Infinity = 전체
const WIN_STOPS = [10, 20, 50, 100, 200, 500, Infinity];

const COLORS = ["#60a5fa", "#f472b6", "#4ade80", "#fbbf24", "#f87171"];
// 실행을 겹칠 때 쓰는 색.  한 번 준 색은 세션 내내 그 실행 것이다.
const RUN_COLORS = ["#60a5fa", "#f472b6", "#4ade80", "#fbbf24", "#a78bfa",
                    "#f87171", "#22d3ee", "#fb923c"];
// 겹칠 때는 색이 실행, 선 모양이 계열을 뜻한다
const DASH = [[], [6, 3], [2, 3], [9, 3, 2, 3]];
const DASH_CSS = ["solid", "dashed", "dotted", "double"];

const INK = {grid: "#262d36", zero: "#3a434f", dim: "#8b95a3", ref: "#6b7684",
             cursor: "#c7d2e0"};
const POLL_MS = 3000;
const $ = id => document.getElementById(id);

const S = {
  runs: [],                                  // /api/runs 목록
  run: null,                                 // 기준 실행 -- 카드 / 전적 표 / 재생 탭
  pinned: false,                             // 손으로 고른 적이 있나 (있으면 자동 추종 안 함)
  sel: new Set(),                            // 곡선에 겹쳐 그릴 실행들
  data: new Map(),                           // 실행 -> {meta, ups, eps}
  colors: new Map(),                         // 실행 -> 색 (고정)
  win: 100, all: false,                      // 전적 표 창
  sort: {k: "key", dir: 1},                  // 전적 표 정렬
  xax: localStorage.getItem("viewer.xax") || "iter",   // x 축 단위
  ema: +(localStorage.getItem("viewer.ema") || 8),     // 곡선 지수이동평균 창 (1 = 원본)
  cursor: null,                              // 보고 있는 이터레이션.  null = 현재(최신)
  loaded: false, polled: "", sig: "", legSig: "",
  rows: new Map(),                           // 전적 표 <tr> 재사용
  // 🔴 **좌석 없는 상대(은퇴·보관·졸업) 목록의 페이지.**  실행이 길어지면 이
  // 목록만 수십~수백 줄이 되어 화면이 끝없이 늘어난다.  **3 초 폴링이 이 값을
  // 건드리면 안 된다** -- 보던 페이지가 매번 1 로 돌아가면 쓸 수가 없다
  // (`syncTable` 이 <tr> 를 재사용하는 것과 같은 이유다).
  page: 1,
};
//: 한 페이지에 보여줄 "좌석 없음" 줄 수.
const PAGE_N = 20;

/** 기준 실행의 기록 전체.  아직 안 받았으면 빈 것. */
const cur = () => S.data.get(S.run)
  || {meta: {}, ups: [], eps: [], pool: {}, fixed: [], league: null, exp: null,
      career: [], epsCut: false, epsTotal: null, epsCap: null};
/** 기준 실행을 지금 커서 시점으로 자른 것 -- 카드와 전적 표가 쓴다. */
const curCut = () => sliceTo(cur(), S.run);
/** 곡선에 올릴 실행들.  기준 실행은 항상 들어간다. */
const active = () => S.runs.map(r => r.name).filter(n => n === S.run || S.sel.has(n));

/** 지금 커서가 가리키는 이터레이션.  null(=현재)이면 최신. */
const curIter = () => S.cursor === null ? maxIter() : S.cursor;

/** 겹친 실행을 통틀어 가장 멀리 간 이터레이션.  슬라이더의 오른쪽 끝이다. */
function maxIter() {
  let m = 1;
  for (const n of active()) {
    const d = S.data.get(n);
    if (!d) continue;
    m = Math.max(m, d.ups.length);
    if (d.eps.length) m = Math.max(m, iterOfStep(n, d.eps[d.eps.length - 1].step || 0) || 0);
  }
  return m;
}

/** 누적 타임스텝 -> 이터레이션.
 *
 *  🔴 `step / 롤아웃 크기` 로 나누면 안 된다.  롤아웃 크기는 **실행 도중에 바뀔 수
 *  있고** (`runs/g0probe` 는 환경이 43,648 -> 65,472 로 늘어 4,190,208 -> 6,285,312),
 *  `run.json` 에는 **지금 값만** 있다.  그 값으로 나누면 앞 구간 판이 통째로 앞으로
 *  당겨진다 -- 첫 판이 진짜 이터 63 인데 42 로 찍혔다 (1.5 배).
 *
 *  진행 기록을 찾아 쓴다: `time/total_timesteps` 가 이 스텝 이상인 **첫 줄**의 번호.
 *  되감긴 줄은 이미 걷어낸 뒤라 단조롭고, 롤아웃이 바뀌어도 맞는다.
 *  진행 기록이 없는 실행에서만 나눗셈으로 물러선다. */
function iterOfStep(name, step) {
  const ups = (S.data.get(name) || {}).ups || [];
  if (!ups.length) {
    const k = rolloutOf(name);
    return k ? step / k : null;
  }
  let lo = 0, hi = ups.length - 1, ans = ups.length - 1;
  while (lo <= hi) {
    const m = (lo + hi) >> 1;
    if ((ups[m]["time/total_timesteps"] ?? 0) >= step) { ans = m; hi = m - 1; }
    else lo = m + 1;
  }
  return ans + 1;
}

/** 이터레이션 N 시점으로 자른다.
 *
 *  **에피소드는 N 번째 진행 기록 줄의 누적 타임스텝 이하인 것만 남긴다.**
 *  에피소드 행의 `step` 은 그 판이 끝난 순간의 누적 타임스텝이다.  `N x 롤아웃`
 *  으로 자르면 롤아웃이 바뀐 구간에서 어긋난다 (`iterOfStep` 주석).
 *  이터레이션 로그는 앞에서 N 줄만 -- 되감긴 줄을 걷어낸 뒤라 한 줄이 이터 하나다. */
function sliceTo(d, name) {
  if (S.cursor === null) return d;
  const row = d.ups[Math.min(S.cursor, d.ups.length) - 1];
  const cap = row ? (row["time/total_timesteps"] ?? Infinity)
    : S.cursor * (rolloutOf(name) || 0) || Infinity;
  return {
    ...d,
    ups: d.ups.slice(0, S.cursor),
    eps: d.eps.filter(r => (r.step ?? 0) <= cap),
  };
}

function runColor(name) {
  if (!S.colors.has(name)) S.colors.set(name, RUN_COLORS[S.colors.size % RUN_COLORS.length]);
  return S.colors.get(name);
}

/** 착취자 가상 실행인가.  맞으면 `/api/runs` 가 준 그 줄, 아니면 `null`.
 *
 *  착취자(`mirror_a`/`mirror_b`/`aggro`/`cautious`)는 Main 과 **한 프로세스·한 배치**에서 돌고
 *  폴더도 Main 것 하나뿐이다.  서버가 `progress_exp_<성향>.json` 을 보고 가상
 *  실행으로 끼워 주는데(`viewer/server.py` 의 `EXP_TAG`), 이름 규칙은
 *  **`<Main 실행 이름>-exploiter-<성향>`** 이다 (예 `g0probe-exploiter-aggro`).  이름은 파일에서
 *  읽으므로 옛 실행(press/guard/drain/flank)도 그대로 뜬다.
 *  그 줄에는 `kind: "exploiter"` 와 `main` / `exploiter` 칸이 더 있다. */
const expOf = name => {
  const r = S.runs.find(x => x.name === name);
  return r && r.kind === "exploiter" ? r : null;
};

/** 실험 실행(`labs`)인가.  맞으면 `/api/runs` 가 준 그 줄, 아니면 `null`.
 *
 *  `runs/labs/<이름>/` 폴더 하나가 실험 실행 하나다 (`viewer/server.py` 의
 *  `LAB_TAG`).  이름은 `labs-<이름>`.  본학습이 아니므로 **곡선이 Main 과 다를
 *  수 있다** -- `rollout/*` 이 통째로 없을 수 있고, 그때 0 을 찍으면 안 된다
 *  (이 저장소가 이미 한 번 고친 문제다).  없는 칸은 비워 두고 왜 비었는지를
 *  칸 아래에 적는다. */
const labOf = name => {
  const r = S.runs.find(x => x.name === name);
  return r && r.kind === "lab" ? r : null;
};

/** 착취자의 판 기록·궤적은 **Main 과 따로** 남는다 (2026-09-21 부터 화면에도 뜬다).
 *  Main 의 판 기록에 섞으면 `rollout/ep_rew_mean` 이 두 목적함수의 평균이 된다. */
const EXP_EP_WHERE = "착취자 판 기록·재생은 runs/<main>/exp_<name>/ 아래 " +
  "(Main 판 기록에 안 섞임)";

/** s0_20260915-163525 -> "s0 16:35:25".  범례에 폴더 이름을 통째로 넣으면 안 읽힌다.
 *  머리글자는 시드가 아니라 **경로**다 (`s` = CPU, `g` = GPU) -- 한 글자로 묶어
 *  잡으면 GPU 실행 이름이 통째로 남아 칩이 넘친다.
 *  착취자는 `<Main> · <성향>` 으로 줄인다 -- 어느 Main 에 딸린 것인지가 보여야 한다. */
function shortRun(name) {
  const e = /^(.+)-exploiter-(\w+)$/.exec(name || "");
  if (e) return `${shortRun(e[1])} · ${e[2]}`;
  if ((name || "").startsWith("labs-")) return name.slice(5);
  const m = /^([a-z]\w*)_\d{8}-(\d{2})(\d{2})(\d{2})$/.exec(name || "");
  return m ? `${m[1]} ${m[2]}:${m[3]}:${m[4]}` : (name || "?");
}

// ---------------------------------------------------------------- 데이터

async function get(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path} -> ${r.status}`);
  return r.json();
}

async function refreshRuns() {
  const d = await get("/api/runs");
  // 학습 중인 실행이 목록 맨 앞에 오게 한다 -- 지금 도는 것부터 눈에 띄어야 한다
  S.runs = (d.runs || []).slice().sort((a, b) => (b.live ? 1 : 0) - (a.live ? 1 : 0));
  // 착취자 자리 이름 이력 -- `expName` 이 `expsnap_mirror_b@42870` 같은 자리 이름을 한국어 이름으로 바꾼다
  globalThis.EXP_HIST = (S.runs.find(r => !r.kind && r.exp_labels) || {}).exp_labels || {};
  if (!S.runs.length) return;
  const keep = S.run || d.latest;
  S.run = S.runs.some(r => r.name === keep) ? keep : S.runs[0].name;
  // 손으로 고르기 전까지는 학습 중인 실행을 따라간다.  안 그러면 새 학습이
  // 시작돼도 화면은 지난 실행에 머물러 카드가 옛 이터를 계속 보여준다.
  //
  // 🔴 **착취자는 따라가지 않는다.**  Main 과 같은 프로세스라 셋 다 "학습 중"
  // 으로 뜨는데, 그중 하나를 집으면 기본 화면이 Main 이 아니게 된다.
  // 그리고 **손으로 고른 뒤에는(`S.pinned`) 아무것도 덮지 않는다** -- 안 그러면
  // 착취자를 보다가 3 초마다 Main 으로 튕긴다.
  // 🔴 실험(`labs`)도 따라가지 않는다 -- 본학습이 아니다 (서버의 `_latest` 와
  // 같은 판단).  화면이 저절로 여는 것은 언제나 Main 이어야 한다.
  const live = S.runs.find(r => r.live && !r.kind);
  if (!S.pinned && live && live.name !== S.run) pick(live.name);
  S.sel = new Set([S.run]);          // 단일 선택 (겹쳐 보기는 `pick` 주석)
  for (const r of S.runs) runColor(r.name);        // 색은 등장 순서로 고정
  drawRunPicker();
}

/** 되감긴 줄을 걷어낸 진행 기록.
 *
 *  🔴 `progress.json` 은 **단조롭지 않다.**  이어받기가 체크포인트로 되감으면 그
 *  뒤에 찍혀 있던 줄은 버려진 일인데 파일에는 그대로 남는다.  `runs/g0probe` 는
 *  이터가 225 -> 1, 31 -> 1, 19 -> 1 로 세 번 되감겼고 그런 줄이 15 개다.
 *  그대로 그리면 **누적 타임스텝 축에서 곡선이 뒤로 감기고**, 줄 수로 이터를 세면
 *  버려진 일까지 더해 15 이터 부풀린다.
 *
 *  규칙은 하나다 -- `time/total_timesteps` 가 **증가하도록** 뒤에서 덮어쓴다.
 *  남은 줄은 엄격히 증가하고, 그 개수 x 롤아웃이 마지막 누적 스텝과 맞는다
 *  (실측 392 줄 <-> 1,933,780,992 스텝).  걷어낸 수는 화면에 적는다. */
function cleanUps(rows) {
  const keep = [];
  let drop = 0;
  const ts = r => r["time/total_timesteps"];
  for (const r of rows) {
    const t = ts(r);
    if (t === undefined || t === null) { keep.push(r); continue; }
    while (keep.length) {
      const p = ts(keep[keep.length - 1]);
      if (p === undefined || p === null || p < t) break;
      keep.pop(); drop++;
    }
    keep.push(r);
  }
  return {rows: keep, drop};
}

/** 실행 하나의 기록 세 개.  meta 는 실행마다 rollout 이 다를 수 있어 따로 받는다. */
async function loadRun(name) {
  const q = `run=${encodeURIComponent(name)}`;
  // 🔴 **이어 받는다** (2026-09-21).  전에는 3 초마다 진행 기록 34 MB · 판 기록
  // 7 MB 를 통째로 다시 받아, 서버가 밀려 첫 화면이 "연결 중..." 에 수십 초 멈췄다.
  // 가진 줄 수(`from`)를 보내고 그 뒤만 받는다.  서버가 `start` 0 으로 답하면
  // (파일이 새로 쓰였거나 Main 이 되감겼으면) 가진 것을 버리고 새로 받는다.
  if (!S.raw) S.raw = new Map();
  const c = S.raw.get(name) || {ups: [], sig: "", eps: []};
  const [meta, upsNew, epsNew, pool, career] = await Promise.all([
    get(`/api/meta?${q}`),
    get(`/api/metrics?${q}&from=${c.next ?? c.ups.length}&sig=${c.sig}`),
    get(`/api/episodes?${q}&from=${c.epsTotal || 0}`),
    // 셀프플레이 상대풀의 지금 뽑을 비중.  옛 실행에는 없으므로 실패해도 넘어간다.
    get(`/api/pool?${q}`).catch(() => ({w: {}, elo: null})),
    // 상대별 **누적** 전적.  판 기록 창(MAX_ROWS)에서 빠진 졸업 상대도 표에 남기려면 필요하다
    get(`/api/opponents?${q}`).catch(() => ({rows: []}))]);
  // 🔴 이어 받은 응답의 시작(`start`)이 지금 가진 줄 수와 다르면 **버린다** (2026-11-20).  전에는
  // "새로 쓰인 파일" 로 보고 그 응답(최근 몇 줄)으로 통째로 갈아 끼워, 그래프가 가끔 짧은 데이터로 바뀌었다
  // (느린 폴링이 겹쳐 같은 `from` 응답이 두 번 오면 생긴다).  `start` 0 일 때만 새로 받는다.
  // 11-29: 서버가 처음 받을 때 앞쪽을 솎아 보낸다 -- 줄 수가 아니라 서버가 준 `next` 로 이어 받는다
  if (+upsNew.start > 0 && +upsNew.start !== (c.next ?? c.ups.length)) return;
  if (+epsNew.start > 0 && isFinite(+epsNew.start) && +epsNew.start !== (c.epsTotal || 0)) return;
  const fresh = (resp, have) => !(+resp.start > 0) || +resp.start !== have;
  // 11-29: 처음 받을 때 앞쪽을 솎아 보낸 것 (`dec`) 을 원래 줄 수로 다시 편다 -- 뷰어는 줄 번호를 이터로 쓴다
  // (전에는 새로고침마다 이터가 줄어 보였다).  솎은 줄은 그 자리의 대표 줄을 되풀이한다.
  const expand = (resp) => {
    const rows = resp.rows || [], dz = resp.dec;
    if (!dz || !(+dz.stride > 1)) return rows;
    const out = [], st = +dz.stride, no = +dz.n_old, ns = +dz.n_sent_old;
    for (let i = 0; i < ns; i++) { const r = rows[i]; for (let j = i * st; j < Math.min((i + 1) * st, no); j++) out.push(r); }
    for (let i = ns; i < rows.length; i++) out.push(rows[i]);
    return out;
  };
  c.ups = fresh(upsNew, c.next ?? c.ups.length) ? expand(upsNew)
    : c.ups.concat(upsNew.rows || []);
  c.next = isFinite(+upsNew.next) ? +upsNew.next : c.ups.length;
  c.sig = upsNew.sig ?? "";
  if (fresh(epsNew, c.epsTotal || 0)) c.eps = epsNew.rows || [];
  else c.eps = c.eps.concat(epsNew.rows || []);
  if (isFinite(+epsNew.cap) && c.eps.length > +epsNew.cap) c.eps = c.eps.slice(-+epsNew.cap);
  c.epsTotal = isFinite(+epsNew.total) ? +epsNew.total : c.eps.length;
  S.raw.set(name, c);
  const ups = {rows: c.ups};
  const eps = {rows: c.eps, truncated: epsNew.truncated, total: epsNew.total, cap: epsNew.cap};
  const up = cleanUps(ups.rows || []);
  S.data.set(name, {meta: meta.meta || {}, ups: up.rows, rewound: up.drop,
                    eps: eps.rows || [],
                    // 🔴 판 기록은 서버 상한(`server.MAX_ROWS`)에서 **잘린다.**
                    // 잘린 사실이 화면에 없으면 앞쪽을 잃은 창을 "원래 저랬다"
                    // 로 읽게 된다 -- 말없이 잘리면 화면이 조용히 틀려진다.
                    // 서버가 분모(`total`)와 창(`cap`)을 같이 준다.
                    epsCut: !!eps.truncated,
                    epsTotal: isFinite(+eps.total) ? +eps.total : null,
                    epsCap: isFinite(+eps.cap) ? +eps.cap : null,
                    pool: pool.w || {}, fixed: pool.fixed || [], elo: pool.elo,
                    // 리그 경로에만 있는 칸 (좌석 배정 · 구성원).  CPU 실행은 없다.
                    league: pool.league || null,
                    // 상대별 전적이 상대풀 파일에 실렸으면 그것을 쓴다 (리그 담당 작업).
                    rec: pool.rec || null,
                    // 착취자 셋이 Main 을 몇 % 로 이기는가 (2026-09-18).  착취자를
                    // 안 쓰는 실행에는 없다 -- `null` 이면 그 칸을 안 그린다.
                    exp: pool.exp || null,
                    career: career.rows || []});
}

let _polling = false;
async function poll() {
  // 🔴 한 번에 하나만 (2026-11-20) -- 폴링이 3 초보다 오래 걸리면 다음 폴링이 같은 `from` 으로 겹쳐 떴다
  if (_polling) return;
  _polling = true;
  try {
    if (!S.run) {
      await refreshRuns();
      if (!S.run) return setStatus("runs/ 에 실행 없음");
    }
    const names = active();                        // 체크된 실행만 부른다
    await Promise.all(names.map(loadRun));
    for (const k of [...S.data.keys()]) if (!names.includes(k)) S.data.delete(k);
    S.loaded = true;
    S.polled = new Date().toLocaleTimeString();
    draw();
    showStatus();
  } catch (e) {
    // 🔴 콘솔에도 남긴다 -- 상태줄은 다음 폴링의 `showStatus` 가 덮어써서, 그리기
    // 도중에 난 오류가 화면에서 흔적 없이 사라진다 (표만 비어 있는 채로).
    console.error(e);
    setStatus(`오류: ${e.message}`);
  } finally {
    _polling = false;
  }
}

/** 상태줄 -- 이터레이션이 맨 앞이다.  스크럽 중에는 커서 시점의 수를 보여준다. */
function showStatus() {
  if (!S.loaded) return;
  const d = curCut();
  // 🔴 착취자 화면에서 이 수는 **Main 축 위의 자리**다 (곡선 x 축·커서가 쓰는
  // 값).  `iteration` 카드의 큰 숫자는 착취자 자신이 배운 이터라 둘이 다르다 --
  // 어느 쪽 눈금인지 안 적으면 같은 이름 밑에 두 수가 다르게 보인다.
  // 12-02: 줄 수 대신 학습이 센 실제 이터 (`time/iterations`) -- 착취자 화면은 원래대로 Main 축 줄 수
  const _ri = d.ups.length ? +d.ups[d.ups.length - 1]["time/iterations"] : NaN;
  setStatus(`이터 ${(!expOf(S.run) && isFinite(_ri) && _ri > 0 ? _ri : d.ups.length).toLocaleString()}` +
            (expOf(S.run) ? " (Main 축)" : "") +
            // 🔴 서버 상한에 닿으면 이 수는 **파일 줄 수가 아니라 화면에 온 줄
            // 수**다.  칩에는 파일 줄 수(`games`)가 뜨므로, 같은 이름표 밑에
            // 두 수가 다르게 보인다 -- 잘렸으면 잘렸다고 여기서도 적는다.
            ` · 기록 판 ${d.eps.length.toLocaleString()}` +
              (d.epsCut ? ` / 전체 ${(d.epsTotal || 0).toLocaleString()}` : "") +
            `${S.cursor !== null ? ` · 과거 시점 (최대 ${maxIter().toLocaleString()})` : ""}` +
            `${active().length > 1 ? ` · 실행 ${active().length} 개` : ""}` +
            `${S.polled ? ` · ${S.polled}` : ""}`);
}

const setStatus = t => setText($("status"), t);

/** 글자가 그대로면 DOM 을 건드리지 않는다. */
function setText(el, v) {
  const s = String(v);
  if (el && el.textContent !== s) el.textContent = s;
}

// ---------------------------------------------------------------- 그리기

function draw(force) {
  // 끝난 실행은 폴링해도 내용이 같다.  같으면 캔버스까지 건너뛴다.
  const sig = active().map(n => {
    const d = S.data.get(n);
    return `${n}:${d ? d.eps.length : -1}/${d ? d.ups.length : -1}`;
  }).join(",") + `|${S.run}|${S.win}|${S.all}|${S.sort.k}${S.sort.dir}|${S.xax}` +
    `|${S.cursor}|${S.ema}|${S.page}`;
  if (!force && sig === S.sig) return;
  S.sig = sig;
  drawScrub();
  drawRunHead();
  drawCards();
  drawCharts();
  drawRecord();
  showStatus();
  // 🔴 **표도 "몇 번째 iteration 의 값인지" 를 적는다.**  카드(iteration 칸)·곡선
  // (칸 아래 읽기줄)·커서는 이미 적고 있었는데 표만 안 적어서, 커서를 과거로
  // 끌면 표가 어느 시점인지 화면 어디에도 없었다.  셋이 같은 시점인지 한눈에
  // 봐야 한다.  `sliceTo` 로 표도 같이 잘리므로 이 수가 곧 표의 시점이다.
  const _ru = curCut().ups, _rr = _ru.length ? +_ru[_ru.length - 1]["time/iterations"] : NaN;   // 12-02 줄 수 대신 실제 이터
  setText($("record-run"), `${S.run || "-"} · 이터 ` +
    `${(!expOf(S.run) && isFinite(_rr) && _rr > 0 ? _rr : curIter()).toLocaleString()}${expOf(S.run) ? " (Main 축)" : ""}` +
    `${S.cursor !== null ? " (과거 시점)" : ""}` +
    // 🔴 착취자 줄만 예외다.  그 전적은 `pool_w.json` 의 지금 값 한 벌이라
    // 과거 이력이 없다 -- 커서를 끌어도 숫자가 안 변한다.  그렇다고 적는다.
    (expOf(S.run) ? " · pool_w.json 최신 (커서 안 따름)" : ""));
  setText($("meta"), Object.entries(cur().meta)
    .map(([k, v]) => `${k} = ${JSON.stringify(v)}`).join("\n") || "(비어 있음)");
}

// ---------------------------------------------------------------- 실행 고르기

/** 실행 한 줄 요약.  /api/runs 가 games/updates 를 주면 그것을 쓴다 -- workers 는
 *  에피소드 수가 아니라 환경 수(= episodes_*.jsonl 파일 수)라 그대로 쓰면 안 된다. */
const runSub = r => r.kind === "exploiter"
  // 착취자는 판 기록도 궤적도 없다.  **그 칸을 0 으로 적지 않고 "없다" 로 적는다** --
  // `logged eps 0` 은 "판이 안 끝났다" 로 읽혀 고장처럼 보인다.
  // 🔴 `updates` 는 **Main 축 위의 자리**지 이 착취자가 돈 이터 수가 아니다.
  // 칩에까지 그 수를 `iteration` 이라고 적으면 목록에서 Main 과 나란히 서서
  // 같은 이터를 돈 것처럼 보인다 -- 칩에는 **자기 이터**를 적고 붙은 지점을
  // 같이 둔다 (`server._exp_stat` 의 `own`).
  ? `이터 ${(isFinite(+r.own_iters) ? +r.own_iters
       : Math.max(0, (r.log_rows || 0) - (r.rewound || 0))).toLocaleString()}` +
    (r.first_it ? ` · Main 이터 ${r.first_it.toLocaleString()} 부터` : "") +
    // 🔴 판 기록은 여전히 없다.  궤적은 **실행별 폴더**에 따로 쌓인다.
    ` · 판 기록 없음 · 재생 ${r.replays ?? 0}`
  : r.games !== undefined || r.updates !== undefined
  // `games` 는 **기록에 남은** 판 수다 (이터당 상한으로 잘린다).  진짜 끝난 판 수가
  // 아니므로 "에피소드" 가 아니라 "기록 판" 이라고 적는다.
  ? `기록 판 ${(r.games ?? 0).toLocaleString()}` +
    ` · 이터 ${(r.updates ?? 0).toLocaleString()} · 재생 ${r.replays}` +
    (r.rewound ? ` · 되감김 ${r.rewound}` : "") +
    waitNote(r)
  : `환경 ${r.workers} · 재생 ${r.replays}`;

/** 에피소드가 아직 하나도 안 끝났을 때 "몇 iteration 더 기다리면 되는지".
 *
 *  **빈 그래프를 고장으로 읽지 않게 하려고** 붙인다.  에피소드 기록으로 그리는
 *  그래프는 첫 에피소드가 끝나야 한 점이라도 찍히는데, GPU 경로에서는 그 구간이
 *  길다 -- 환경을 아무리 늘려도 한 에피소드의 **길이**는 안 줄기 때문이다.
 *  `t_max` 200 초에 `n_steps` 64 면 63 iteration, 약 8 분이다.  그 8 분을 배선
 *  고장으로 읽으면 멀쩡한 실행을 멈추게 된다. */
const waitNote = r => {
  if (r.games || !r.first_ep_it) return "";
  const left = r.first_ep_it - (r.updates || 0);
  // 🔴 **"~0 it" 은 거짓말이다** (2026-09-19).  이 안내의 뜻은 "조금만 기다리면
  // 나온다" 인데, 그 이터를 이미 한참 지났는데도 판이 0 이면 기다릴 것이 아니라
  // **애초에 안 남기는 실행**이다 (실험 실행이 그렇다 -- 판 기록이 규약상 선택).
  // 실측: 이터 90 짜리 `labs` 실행이 "first episode in ~0 it" 으로 떴다.
  return left > 0 ? ` · 첫 판까지 ~${left} 이터` : " · 판 기록 없음";
};

/** 모델 문자열은 헤더에 통째로 넣기엔 길다.  알고리즘 · 입출력 · 파라미터 수만
 *  남기고 전체는 title 로 붙인다 (원문은 run.json 의 policy). */
function shortModel(m) {
  if (!m) return "";
  const algo = String(m).trim().split(/\s+/)[0];
  const io = /(\d+)\s*->[\s\S]*->\s*(\d+)/.exec(m);
  const p = /([\d,]+)\s*params/.exec(m);
  return [algo, io ? `${io[1]}→…→${io[2]}` : null, p ? `파라미터 ${p[1]}` : null]
    .filter(Boolean).join(" · ");
}

const ago = s => !isFinite(s) ? ""
  : s < 60 ? `${Math.round(s)}초 전`
  : s < 3600 ? `${Math.round(s / 60)}분 전`
  : s < 86400 ? `${Math.round(s / 3600)}시간 전`
  : `${Math.round(s / 86400)}일 전`;

/** live / age / 진행도 배지.  live 판정은 서버 시계로 한 것이라 그대로 믿는다. */
function runBadge(r) {
  if (r.live) return `<span class="badge live"><i></i>학습 중</span>`;
  if (r.age === undefined || r.age === null) return "";
  return `<span class="badge done">멈춤 · ${ago(r.age)}</span>`;
}

/** 진행도.  🔴 **학습기가 센 누적 스텝(`steps`)을 쓴다.**
 *
 *  전에는 `이터 수 x 롤아웃 크기` 로 잡았는데 두 군데서 틀린다: 되감긴 줄만큼
 *  부풀고, 롤아웃 크기가 실행 도중 바뀌면 앞 구간이 지금 크기로 계산된다.
 *  실측 2,558,121,984 로 떴고 진짜는 1,933,780,992 였다 (32 % 과대).  같은 화면의
 *  "타임스텝" 카드는 그때도 진짜 값을 보여주고 있어 둘이 어긋나 있었다.
 *  `steps` 를 안 주는 옛 서버 응답에서만 곱셈으로 물러선다. */
function progressOf(r) {
  const done = r.steps || (r.updates || 0) * (r.rollout || 0);
  const goal = r.total_steps || 0;
  if (!done || !goal) return null;
  return {done, goal, pct: Math.min(100, 100 * done / goal), est: !r.steps};
}

/** 헤더 -- 지금 보고 있는 실행의 모델과 진행도. */
function drawRunHead() {
  const r = S.runs.find(x => x.name === S.run);
  const host = $("model");
  if (!r) return setText(host, "");
  const p = progressOf(r);
  const html = [
    r.model ? `<span class="nm" title="${r.model}">${shortModel(r.model)}</span>` : "",
    runBadge(r),
    p ? `<span class="prog" title="${p.est ? `${r.updates} x ${r.rollout} (추정)`
          : "progress.json · 마지막 time/total_timesteps"} / ${p.goal}">` +
        `<u style="width:${p.pct.toFixed(1)}%"></u></span>` +
        `<span class="pv">${p.done.toLocaleString()} / ${p.goal.toLocaleString()} 스텝` +
        ` (${p.pct.toFixed(p.pct < 10 ? 1 : 0)}%)</span>` : "",
  ].filter(Boolean).join("");
  if (host.dataset.sig !== html) { host.dataset.sig = html; host.innerHTML = html; }
}

// ---------------------------------------------------------------- EMA 막대

/** 지수이동평균.  span 1 이면 원본 그대로.  alpha = 2 / (span + 1) 로, 최근 span 개에
 *  무게가 실린다.  곡선이 이터마다 튀어 추세가 안 보여서 이 막대로 고른다. */
function ema(pts, span) {
  if (span <= 1 || pts.length < 2) return pts;
  const a = 2 / (span + 1);
  const out = [];
  let v = null;
  for (const p of pts) {
    v = v === null ? p[1] : v + a * (p[1] - v);
    out.push([p[0], v]);
  }
  return out;
}

function drawScrub() {
  const sl = $("ema");
  if (+sl.value !== S.ema) sl.value = String(S.ema);
  // 시점 커서.  학습 중이면 오른쪽 끝이 계속 늘어나므로, 손으로 잡지 않은 동안은
  // 항상 최신에 붙여 둔다 (`S.cursor === null` 이 "최신" 이다).
  const cs = $("cursor");
  if (cs) {
    const m = maxIter(), N = curIter(), past = S.cursor !== null;
    if (+cs.max !== m) cs.max = String(m);
    if (+cs.value !== N) cs.value = String(N);
    const lab = $("cursor-label");
    // 착취자 화면의 커서는 **Main 이터 축** 위를 움직인다 (두 곡선을 같은 x 에
    // 얹는 유일한 끈이다).  `iteration` 카드의 수와 다르므로 눈금을 적는다.
    const ax = expOf(S.run) ? " · Main 축" : "";
    setText(lab, (past ? `이터 ${N.toLocaleString()} / ${m.toLocaleString()}`
      : `이터 ${m.toLocaleString()} (최신)`) + ax);
    lab.classList.toggle("past", past);
    $("cursor-now").hidden = !past;
  }
  // "N 점 평균" 은 단순이동평균처럼 읽혀 틀린 이름이었다.  span 이 맞다.
  setText($("ema-label"), S.ema <= 1 ? "1 (원본)" : `span ${S.ema}`);
}

/** 실행 하나를 고른다.  **클릭 한 번 = 그 실행 하나만 본다.**
 *
 *  겹쳐 보기(A/B 비교) 코드는 그대로 남겨 뒀다 -- `S.sel` 은 여전히 집합이고
 *  `active()` 도 여러 개를 다룬다.  달라진 것은 **화면에서 고르는 방법**뿐이라,
 *  나중에 비교 화면이 필요하면 여기서 집합에 더하기만 하면 된다.
 *  `byHand` 면 자동 추종을 멈춘다 (`S.pinned`) -- 착취자를 보는 중에 3 초마다
 *  Main 으로 튕기면 안 된다. */
function pick(name, byHand) {
  if (!name) return;
  if (byHand) S.pinned = true;
  S.run = name;
  S.sel = new Set([name]);
  S.page = 1;                       // 실행이 바뀌면 목록도 처음부터다
  S.sig = "";                       // 다음 draw 를 강제한다
  if (byHand && typeof pollReward === "function") setTimeout(pollReward, 0);   // 보상 설정 패널도 그 실행 것으로 (12-03)
  if (byHand && typeof pollObs === "function") setTimeout(pollObs, 0);         // 관측 설정 패널도 (12-03)
}

/** 칩 하나.  `<label>+checkbox` 가 아니라 **버튼**이다 -- 클릭 한 번에 그 실행
 *  하나로 바뀐다. */
function runChip(r) {
  const base = r.name === S.run;
  const ex = r.kind === "exploiter";
  const lab = r.kind === "lab";
  const tip = [r.model,
               ex ? `${r.main} 의 착취자 ${r.label || r.exploiter} · 같은 프로세스·배치 · ` +
                    EXP_EP_WHERE : "",
               // 실험 실행은 본학습이 아니다.  곡선이 비어 있어도 고장이 아니라는
               // 사실이 여기(툴팁, 한국어 허용)에 먼저 적혀 있어야 한다.
               lab ? `실험 실행 -- runs/labs/${r.lab}/.  본학습이 아니라서 ` +
                     `rollout/* 같은 칸이 통째로 없을 수 있다 (없는 것은 ` +
                     `0 이 아니라 빈칸이다).  규약은 viewer/README.md 의 labs 절.` : ""]
    .filter(Boolean).join("\n");
  return `<button type="button" class="runchip${base ? " base" : ""}` +
    `${r.live ? " running" : ""}${ex ? " exp" : ""}${lab ? " lab" : ""}" ` +
    `data-run="${r.name}"` +
    `${base ? ' aria-current="true"' : ""}` +
    `${tip ? ` title="${tip.replace(/"/g, "&quot;")}"` : ""}>` +
    `<i style="background:${runColor(r.name)}"></i>` +
    // 착취자 줄에서는 Main 이름이 머리표로 이미 붙으므로 성향만 적는다
    `<span class="nm">${ex ? (r.label || r.exploiter) : shortRun(r.name)}</span>` +
    runBadge(r) +
    `<span class="sub">${runSub(r)}</span></button>`;
}

/** 실행 칩 두 줄.
 *
 *  🔴 **위는 실행, 아래는 그 실행의 착취자.**  성격이 다른 목록이라 줄을 가른다 --
 *  위는 "어느 학습을 볼까"(서로 바꿔 고르는 선택지)이고, 아래는 "그중 누구를
 *  들여다볼까"(지금 실행에 딸린 것)다.  한 줄에 섞으면 형제처럼 보이는데 실제로는
 *  부모-자식이고, 실행이 쌓이면 착취자가 그 사이에 끼어 찾기 어려워진다.
 *
 *  **선택은 두 줄에 걸쳐 하나뿐이다** -- 착취자를 고르면 위 줄의 표시가 풀린다.
 *  착취자가 없는 실행(옛 실행·CPU 실행)에서는 아래 줄을 **통째로 감춘다**.
 *  빈 줄을 남기면 "착취자가 죽었나" 로 읽힌다. */
function drawRunPicker() {
  const host = $("runsel");
  // 착취자 줄은 **지금 고른 실행**에 딸린 것만 보여준다.  착취자를 보는 중이면
  // 그 착취자의 Main 것을 그대로 둔다 (고르는 순간 줄이 사라지면 안 된다).
  const me = expOf(S.run);
  // 실험 실행을 보는 중이면 위 줄의 주인은 그대로 둔다 (착취자와 같은 규칙).
  const owner = me ? me.main : (labOf(S.run) ? null : S.run);
  const mains = S.runs.filter(r => !r.kind);
  const kids = S.runs.filter(r => r.kind === "exploiter" && r.main === owner);
  const labs = S.runs.filter(r => r.kind === "lab");

  const sig = S.runs.map(r => `${r.name}:${runSub(r)}:${r.live}:${Math.round(r.age || 0)}`)
    .join("|") + `|${S.run}|${owner}`;
  if (host.dataset.sig !== sig) {
    host.dataset.sig = sig;
    host.innerHTML = mains.map(runChip).join("");
    const row = $("exp-row"), eh = $("runsel-exp");
    if (row && eh) {
      row.hidden = !kids.length;
      eh.innerHTML = kids.length
        ? `<span class="owner" title="부모 실행">${shortRun(owner)} →</span>` +
          kids.map(runChip).join("")
        : "";
    }
    // 🔴 **실험 줄은 비어도 감추지 않는다.**  착취자 줄과 다른 판단이다:
    // 착취자는 "이 실행에 딸린 것" 이라 없으면 없는 것이 당연하지만, `labs` 는
    // 독립된 갈래라 줄이 사라지면 그런 갈래가 있다는 사실 자체가 안 보인다.
    // 비면 **어디에 무엇을 넣으면 되는지**를 그 자리에 적는다.
    const lh = $("runsel-lab");
    if (lh) {
      lh.innerHTML = labs.length ? labs.map(runChip).join("")
        : `<span class="owner" title="viewer/README.md — labs">` +
          `비어 있음 — 실험 실행을 runs/labs/&lt;이름&gt;/ 에 넣는다</span>`;
    }
  }
  document.querySelectorAll("#runsel button[data-run], #runsel-exp button[data-run], " +
                            "#runsel-lab button[data-run]")
    .forEach(b => {
      const on = b.dataset.run === S.run;
      b.classList.toggle("base", on);
      if (on) b.setAttribute("aria-current", "true");
      else b.removeAttribute("aria-current");
    });
  // 헤더의 기준 실행 선택
  const sel = $("run");
  const rsig = S.runs.map(r => `${r.name}:${runSub(r)}`).join("|");
  if (sel.dataset.sig !== rsig) {
    sel.dataset.sig = rsig;
    sel.innerHTML = S.runs.map(r =>
      `<option value="${r.name}">${r.kind === "exploiter" ? `${r.main} 착취자 ${r.label || r.exploiter}` : r.name}  (${runSub(r)})</option>`).join("");
  }
  if (sel.value !== S.run) sel.value = S.run;
}

// ---------------------------------------------------------------- 카드

// [id, 이름표(영어), 부제 기본값, 비었을 때 왜 비었는지]
// 부제는 **그 수가 어디서 왔는지**를 적는 자리다.  같은 화면에 모집단과 잘린
// 표본이 섞여 있어, 부제 없이는 어느 쪽인지 구분할 방법이 없다.
const NO_ITER = "-";
const NO_EP = "-";
const CARDS = [
  ["it", "이터", "progress.json · 줄 수", NO_ITER],
  ["st", "누적 스텝", "progress.json · 마지막 줄", NO_ITER],
  ["fps", "fps", "time/fps", NO_ITER],
  ["el", "경과", "마지막 기록 ts 까지", "-"],
  ["wld", "결과  격추 / 판정승 / 무 / 판정패 / 피격 / 동시 / 추락", "rollout/*_rate", NO_EP],
  // 이름은 `return` 이다.  SB3 의 키가 `ep_rew_mean` 이라 "보상" 처럼 읽히지만
  // 안에 든 값은 `vec.ep_ret += rew` -- 한 판의 보상을 **전부 더한 것**이라
  // 정의상 리턴(Sutton & Barto 의 G_t)이다.  키는 SB3 호환 때문에 그대로 두고
  // (바로 아래 칸이 출처로 보여 준다) 화면에 뜨는 말만 바로잡는다.
  ["ret", "리턴", "rollout/ep_rew_mean", NO_EP],
  ["eps", "판 수", "모집단 / 기록", NO_EP],
  ["ent", "entropy_true", "train/entropy_true", NO_ITER],
  ["kl", "approx_kl", "train/approx_kl", NO_ITER],
  ["ev", "크리틱 예측률", "train/explained_variance", NO_ITER],
  ["tk", "격추까지 ⚠", "중앙값 [s] · 최근 100 판", "창 안에 격추 없음"],
  ["wez", "WEZ 체류 ⚠", "평균 [s] · 최근 100 판", NO_EP],
];
//: 판에서 나오는 칸들.  착취자 실행에서는 **영영 빈다** -- 그 칸만 따로 적는다.
const EP_CARDS = ["wld", "ret", "eps", "tk", "wez"];

/** 🔴 **판 기록이 서버 상한에서 잘렸으면 그 사실 한 줄.**  안 잘렸으면 빈 글자.
 *
 *  `/api/episodes` 는 최근 `server.MAX_ROWS` 줄만 넘긴다.  상한에 닿는 순간부터
 *  판 기록으로 그리는 곡선 여섯 칸과 표의 ⚠ 표본 칸이 **앞쪽을 잃은 창**이
 *  되는데, 전에는 화면 어디에도 그 말이 없었다 -- 말없이 잘리면 화면이 조용히
 *  틀려진다 ("옛 구간이 원래 저랬다" 로 읽힌다).  분모(전체 줄 수)를 같이 적는다. */
function epsCutNote() {
  const d = cur();
  if (!d.epsCut) return "";
  const cap = d.epsCap || 0, tot = d.epsTotal || 0;
  return `episodes_*.jsonl · 전체 ${tot.toLocaleString()} 줄 중 최근 ${cap.toLocaleString()} 줄`;
}

/** 진행 기록에서 그 키의 **마지막 값**과 그것이 몇 번째 이터인지.
 *  띄엄띄엄한 키가 많아서 "언제 값인지" 를 같이 들고 다녀야 한다. */
function lastOf(ups, key) {
  for (let i = ups.length - 1; i >= 0; i--) {
    const v = ups[i][key];
    if (v !== undefined && v !== null && isFinite(v)) return {v: +v, it: i + 1};
  }
  return null;
}

/** 상대별 **모집단** 전적 {태그: [점수합, 판수]}.
 *
 *  출처는 `progress.json` 의 `league/<태그>` -- `gpu/league.League.drain` 이
 *  이터마다 내리는 좌석별 집계이고, **그 이터에 끝난 판 전부**가 들어 있다
 *  (점수 = 승 1 · 무 0.5 · 패 0).  `episodes_*.jsonl` 과 자릿수가 다르다:
 *  g0probe 는 모집단 131,122 판 / 기록 126 판이다. */
function leagueRec(ups) {
  const out = {};
  for (const r of ups) {
    for (const k in r) {
      if (!k.startsWith("league/")) continue;
      const v = r[k];
      if (!Array.isArray(v) || v.length < 2) continue;
      const t = out[k.slice(7)] || (out[k.slice(7)] = [0, 0]);
      t[0] += +v[0] || 0;
      t[1] += +v[1] || 0;
    }
  }
  return out;
}

function drawCards() {
  const host = $("cards");
  if (!host.dataset.built) {
    host.dataset.built = "1";
    host.innerHTML = CARDS.map(([id, k, u]) =>
      `<div class="card"><div class="k">${k}` +
      `<span class="u" id="sub-${id}">${u}</span></div>` +
      `<div class="v" id="card-${id}">-</div></div>`).join("");
  }
  const {eps, ups, meta} = curCut();            // 커서 시점까지로 자른 기록
  const last = eps.slice(-100);
  const n = last.length || 1;
  const tk = last.filter(r => r.won).map(r => r.t).sort((a, b) => a - b);
  const steps = ups.length ? ups[ups.length - 1]["time/total_timesteps"] : 0;
  const iters = ups.length;
  const el = elapsed();

  // -- 모집단에서 오는 칸 ---------------------------------------------------
  const win = lastOf(ups, "rollout/win_rate");
  const died = lastOf(ups, "rollout/died_rate");
  const to = lastOf(ups, "rollout/timeout_rate");
  const mu = lastOf(ups, "rollout/mutual_rate");
  const rew = lastOf(ups, "rollout/ep_rew_mean");
  const fps = lastOf(ups, "time/fps");
  const ent = lastOf(ups, "train/entropy_true");
  const kl = lastOf(ups, "train/approx_kl");
  const ev = lastOf(ups, "train/explained_variance");
  const pop = leagueRec(ups);
  const popLeague = Object.values(pop).reduce((a, t) => a + t[1], 0);
  // 🔴 착취자 기록에는 `league/*` 가 **없다** -- 그 전적은 Main 파일에
  // `exploiter/*` 로 간다 (뷰어가 `league/*` 합을 "Main 이 만난 비중" 의 분모로
  // 쓰기 때문에 일부러 갈라 놨다).  대신 이터마다 찍히는 `rollout/n_ep` 를
  // 더한다 -- **같은 모집단을 같은 곳에서 센 수**다 (`League.take_exp_outcomes`).
  const popNep = ups.reduce(
    (a, r) => a + (isFinite(r["rollout/n_ep"]) ? +r["rollout/n_ep"] : 0), 0);
  const popN = popLeague || popNep;

  const A = actionsOf(meta), lnA = A ? Math.log(A) : 0;
  const tkl = +meta.target_kl;

  const sub = {};
  const stamp = (o, base) => (o && o.it !== iters ? `${base} · @이터 ${o.it}` : base);
  const v = {
    // 12-02 사용자 "뷰어 연동됐나": 줄 수 (5,662) 가 아니라 실제 이터 (`time/iterations`, 재시작 · 되감기와 상관없이 학습이 센 값)
    it: (() => { const ri = ups.length ? +ups[ups.length - 1]["time/iterations"] : NaN;
      return isFinite(ri) && ri > 0 ? ri.toLocaleString() : (iters ? iters.toLocaleString() : null); })(),
    st: steps ? steps.toLocaleString() : null,
    fps: fps ? Math.round(fps.v).toLocaleString() : null,
    el: el.v >= 1 ? dur(el.v) : null,
    // kill / died / draw 를 한 칸에.  셋은 같은 판들을 나눠 가진 값이라 따로 놓으면
    // 더해서 100 이 되는지가 안 보인다.  mutual 은 draw 에 넣는다 (리턴 0 으로 같다).
    // 11-24 사용자: 여섯 갈래 (격추 / 판정승 / 무 / 판정패 / 피격 / 동시격추) -- 합 100.
    wld: win ? (died && to
      ? (() => { const g = k => { const o = lastOf(ups, k); return o ? o.v : null; };
          const dw = g("rollout/dwin_rate"), dl = g("rollout/dloss_rate"), dr = g("rollout/draw_rate");
          // 추락 (19,000 ft 아래 고도 실격패) -- 학습 집계에는 피격에 섞여 있어서, 최근 판 기록
          // (episodes, 2,000 판) 에서 "졌는데 체력이 남았고 최저 고도 19,000 ft 아래" 비율로 떼어 낸다.
          const rec = eps.slice(-2000);
          const crash = rec.length ? rec.filter(r => r.outcome === "died" && r.own_health > 0
            && r.min_alt_ft !== undefined && r.min_alt_ft < 19000).length / rec.length : 0;
          const xs = dw !== null && dl !== null && dr !== null
            ? [win.v, dw, dr, dl, Math.max(0, died.v - crash), mu ? mu.v : 0, crash]
            : [win.v, to.v, died.v, mu ? mu.v : 0];
          return xs.map(x => `${(100 * x).toFixed(1)}%`).join(" / "); })()
      : `${(100 * win.v).toFixed(1)}% / ? / ?`) : null,
    ret: rew ? rew.v.toFixed(3) : null,
    eps: popN ? `${popN.toLocaleString()} / ${eps.length.toLocaleString()}`
      : (eps.length ? eps.length.toLocaleString() : null),
    // 🔴 절대 눈금을 같이 적는다.  "1.4" 만으로는 아무도 판단 못 한다.
    ent: ent ? (lnA ? `${ent.v.toFixed(3)}  (ln${A} 의 ${(100 * ent.v / lnA).toFixed(0)}%)`
      : ent.v.toFixed(3)) : null,
    kl: kl ? (isFinite(tkl) ? `${fmt(kl.v, 1e-5)}  (목표의 ${(100 * kl.v / tkl).toFixed(0)}%)`
      : fmt(kl.v, 1e-5)) : null,
    ev: ev ? ev.v.toFixed(3) : null,
    tk: tk.length ? tk[tk.length >> 1].toFixed(1) : null,
    wez: last.length ? (last.reduce((a, r) => a + (r.wez_time || 0), 0) / n).toFixed(1) : null,
  };
  const rw = (S.data.get(S.run) || {}).rewound || 0;
  sub.it = `time/iterations · 기록 ${iters.toLocaleString()} 줄${rw ? ` (되감긴 ${rw} 줄 뺌)` : ""}`;
  // 🔴 그 이터의 **판 수**를 같이 적는다.  `rollout/win_rate` 는 그 이터에 끝난
  // 판 전부의 비율이지만 그 판이 한 개일 수도 있다 (실측: iteration 250 의
  // win_rate 1.00 이 판 1 개짜리였다).  판 수가 없으면 비율만으로는 못 읽는다.
  // `isFinite(null)` 은 **true** 다 (Number(null) === 0) -- 널 검사를 먼저 한다.
  // 안 그러면 값이 없는 실행에서 "0 판" 이라고 적혀 판이 0 개인 것처럼 읽힌다.
  const nep = win ? ups[win.it - 1]["rollout/n_ep"] : null;
  const hasNep = nep !== undefined && nep !== null && isFinite(nep);
  //: 그 이터의 판 수 꼬리표.  **어느 갈래에서든 붙어야 한다** -- 전에는 `died`/
  //: `timeout` 이 없는 옛 기록에서 이 꼬리표가 빠져 `100.0% / ? / ?` 가 판 수
  //: 없이 떴다 (실측 `g0_20260917-230422`).  판 수 없는 비율은 못 읽는 수다.
  const nepBit = hasNep ? ` · n=${(+nep).toLocaleString()}` : " · 전체 판";
  sub.wld = !win ? "rollout/*_rate 없음"
    : !(died && to)
      ? stamp(win, `rollout/win_rate${nepBit} · died/timeout 없음`)
    : stamp(win, `rollout/*_rate${nepBit}`);
  // 🔴 순서가 중요하다.  전에는 "없다" 를 적은 **다음 줄에서 무조건 덮어써서**
  // 값이 없는 실행에도 "내려온 판 전부" 가 떴다 (있지도 않은 출처를 적은 셈).
  // 출처는 SB3 키 그대로 적되 **키 이름이 틀렸다**는 사실을 같이 적는다 --
  // 이 카드의 이름표가 `return` 인데 출처만 `ep_rew_mean` 이면 같은 값에
  // reward / return 두 말이 붙어 보인다 (곡선 칸 `Return` 과 같은 이야기다).
  sub.ret = rew ? stamp(rew, "rollout/ep_rew_mean · 전체 판")
    : "rollout/ep_rew_mean 없음";
  // 🔴 서버 상한에 닿았으면 **오른쪽 수가 전체가 아니다** -- 그렇다고 적는다.
  const cut = curCut().epsCut
    ? ` · ⚠ 최근 ${(curCut().epsCap || 0).toLocaleString()} / 전체 ` +
      `${(curCut().epsTotal || 0).toLocaleString()}` : "";
  sub.eps = (popLeague ? "Σ league/* · episodes_*.jsonl"
    : popNep ? "Σ rollout/n_ep · 판 기록 없음"
    : "episodes_*.jsonl ⚠") + cut;
  sub.ent = A ? `train/entropy_true · ln${A} = ${lnA.toFixed(3)}`
    : "train/entropy_true";
  sub.kl = isFinite(tkl) ? `train/approx_kl · target_kl ${tkl}` : "train/approx_kl";
  // 🔴 **언제부터 잰 것인지를 적는다.**  `run.json` 의 `started` 는 재개마다 다시
  // 쓰이므로 그것만으로 잰 값은 "이번 구간" 이다 (실측 19 억 스텝짜리가 "2분 0초").
  // 부제는 **짧게** 둔다 -- 길면 카드가 줄 전체로 늘어나 카드 줄이 무너진다.
  sub.el = el.blind ? "판 ts 없음"
    : el.from === "record" ? "첫 판 ts 부터"
    // 되감긴 줄이 있으면 이어받은 실행이다 -- 그때만 "빠져 있다" 고 적는다.
    // 한 번도 안 이어받은 실행에까지 그 경고를 붙이면 멀쩡한 수를 의심하게 된다.
    : el.from === "started" ? (rw ? "run.json started 부터 · 이번 재개만"
                                  : "run.json started 부터")
    : "시작 ts 없음";

  // 🔴 착취자에는 **판 기록이 아예 없다.**  그 칸들을 `-` 로 두면 "아직 판이
  // 안 끝났다" 로 읽혀 기다리게 된다.  "없음" 이라고 적고 부제에 이유를 쓴다.
  const ex = expOf(S.run);
  if (ex) {
    // 부제는 **짧게** 둔다 -- 카드 부제에 긴 문장을 넣으면 카드가 줄 전체로
    // 늘어나 카드 줄이 무너진다.  긴 설명은 곡선 칸 아래에 한 번만 적는다.
    //
    // 🔴 **값이 있으면 덮지 않는다** (2026-09-18).  전에는 다섯 칸을 무조건
    // "착취자에는 판 기록이 없다" 로 덮었다.  이제 착취자도 `rollout/*` 를 남기므로
    // (`train_gpu` 의 "착취자의 `rollout/*`" 블록) `wld`·`ret` 에는 진짜 값이 뜨는데,
    // 부제만 "없다" 로 남으면 **화면이 자기 값을 부정한다**.  `tk`·`wez` 는 여전히
    // 판 기록에서만 나오므로 그 둘만 이 문구를 계속 받는다.
    for (const id of EP_CARDS) {
      if (v[id] === null || v[id] === undefined) sub[id] = "판 기록 없음";
    }
    // 🔴 **큰 숫자가 참이어야 한다** (2026-09-18).  전에는 이 칸에 Main 축 위의
    // 자리(4,918)를 찍고 부제로 "착취자 기록은 814 줄" 이라고 변명했다.  그러면
    // 카드가 "이 실행이 4,918 이터를 돌았다" 고 **주장**하는 셈이다 -- 큰 숫자가
    // 거짓이면 작은 글씨로 고칠 수 없다.  착취자가 실제로 배운 이터를 적는다
    // (`server._exp_stat` 의 `own`).  Main 축 위의 자리는 곡선 x 축과 커서가
    // 쓰는 값이라 부제에 같이 둔다 -- 두 수가 다르다는 사실 자체가 정보다.
    const own = isFinite(+ex.own_iters) ? +ex.own_iters
      : Math.max(0, (ex.log_rows || 0) - (ex.rewound || 0));
    v.it = own ? own.toLocaleString() : null;
    // 리셋(ME-EIE)으로 Main 가중치로 되돌아간 뒤 몇 이터인가.  착취자 숫자를
    // 읽을 때 "지금 사이클에서 얼마나 팠나" 가 곧 표본의 나이다.  서버가
    // `last_reset.it` 을 **화면 이터 축으로 옮겨** 준다 (`_exp_to_screen`).
    const lr = ((cur().exp || {})[ex.exploiter] || {}).last_reset || {};
    // 🔴 **`it_raw` 가 있을 때만 뺀다.**  그 칸은 서버가 이터를 화면 축으로
    // 옮겼다는 표시다 (`_exp_to_screen`).  옛 서버가 도는 중이면 `last_reset.it`
    // 이 리그 날것이라 되감긴 줄 수만큼 틀린 뺄셈이 되는데, 그렇게 나온 수는
    // 틀렸다는 티가 안 난다 -- 모르면 안 적는다.
    // 🔴 `isFinite(null)` 은 **true** 다 (`Number(null) === 0`) -- 널 검사를 먼저
    // 한다.  안 그러면 되돌린 적 없는 착취자(`last_reset` 이 없다)가 "리셋 후
    // 5,013" 으로 뜬다 (= 지금 이터 - 0).  이 저장소가 `rollout/n_ep` 에서 이미
    // 한 번 겪은 자리다.
    const lrIt = lr.it_raw === undefined || lr.it === null || lr.it === undefined
      ? null : +lr.it;
    const since = lrIt !== null && isFinite(lrIt) && iters >= lrIt
      ? iters - lrIt : null;
    sub.it = `착취자 이터` +
      (since === null ? "" : ` · 리셋 후 ${since.toLocaleString()}`) +
      ` · Main 축 ${iters.toLocaleString()}` +
      (ex.first_it ? ` (${ex.first_it.toLocaleString()} 부터)` : "");
    sub.st = "Main total_timesteps · 공유 배치";
    // 🔴 **`fps` 도 착취자 기록에 없다.**  `-` 만 떠 있으면 배선이 끊긴 것인지
    // 값이 없는 것인지 화면에서 가릴 수 없다 -- 왜 없는지를 적는다.
    // (`progress_exp_*.json` 은 `train/*` 만 남긴다.  속도는 한 배치라 Main 것이다.)
    if (!fps) sub.fps = "progress_exp_*.json 에 없음";
  }

  for (const [id, , u, why] of CARDS) {
    const e = $(`card-${id}`);
    const empty = v[id] === null || v[id] === undefined;
    setText(e, empty ? (ex && EP_CARDS.includes(id) ? "-" : why) : v[id]);
    e.classList.toggle("none", empty);
    setText($(`sub-${id}`), sub[id] ?? u);
  }
  drawHealth(ups, eps, meta, iters);
}

// ---------------------------------------------------------------- 고장 무늬

/** **최근 W iteration 안**에 있는 그 키의 값들.
 *
 *  🔴 "있는 값 K 개" 로 잡으면 안 된다.  `rollout/*` 은 띄엄띄엄해서 (g0probe 는
 *  392 이터에 `timeout_rate` 가 11 개뿐) 값 10 개를 모으면 **300 이터를 거슬러
 *  올라간다** -- 지금 전부 시간초과인데도 옛날 격추가 섞여 평균이 희석돼 경고가
 *  안 떴다.  창은 시간(이터)으로 잡고 몇 번째 이터의 값인지도 같이 돌려준다 --
 *  경고 문구에 그 구간을 적어야 근거가 된다. */
function tailOf(ups, key, w = 60) {
  const v = [];
  v.from = v.to = 0;
  for (let i = Math.max(0, ups.length - w); i < ups.length; i++) {
    const x = ups[i][key];
    if (x === undefined || x === null || !isFinite(x)) continue;
    if (!v.length) v.from = i + 1;
    v.to = i + 1;
    v.push(+x);
  }
  return v;
}
/** 띄엄띄엄한 `rollout/*` 용.  **마지막 n 개 값**을 `rollout/n_ep` 로 가중평균한다.
 *
 *  🔴 `rollout/win_rate` 는 그 이터에 끝난 판 전부의 비율이지만 **그 판이 한 개일
 *  수도 있다** (g0probe 는 iteration 250 의 win_rate 1.00 이 판 1 개짜리였고,
 *  303·345 의 timeout 1.00 은 각각 판 1,024 개짜리였다).  판 수를 안 보고 평균하면
 *  판 1 개와 판 1,024 개를 같은 무게로 세게 된다.
 *  판 수를 모르는 옛 기록은 무게 1 로 두고, `n` 에 그렇게 적는다. */
function popTail(ups, key, n = 8) {
  const got = [];
  for (let i = ups.length - 1; i >= 0 && got.length < n; i--) {
    const x = ups[i][key];
    if (x === undefined || x === null || !isFinite(x)) continue;
    const w = +ups[i]["rollout/n_ep"];
    got.push({v: +x, w: isFinite(w) && w > 0 ? w : 1, known: isFinite(w), it: i + 1});
  }
  if (!got.length) return null;
  got.reverse();
  const tw = got.reduce((a, g) => a + g.w, 0);
  return {v: got.reduce((a, g) => a + g.v * g.w, 0) / tw,
          eps: got.every(g => g.known) ? tw : null,
          k: got.length, from: got[0].it, to: got[got.length - 1].it};
}
const popSpan = t => (t.from === t.to ? `이터 ${t.to}` : `이터 ${t.from}~${t.to}`) +
  (t.eps === null ? ` · k=${t.k}` : ` · n=${Math.round(t.eps).toLocaleString()}`);

/** 경고 근거에 붙일 구간 표기.  "언제 값이냐" 가 없으면 근거가 안 된다. */
const span = v => (v.from === v.to ? `이터 ${v.to}` : `이터 ${v.from}~${v.to}`);
const avg = a => a.reduce((x, y) => x + y, 0) / (a.length || 1);

/** 🔴 **이 저장소가 비싸게 배운 고장 무늬**를 화면이 먼저 말한다.
 *
 *  전부 "승률·손실은 멀쩡한데 망가진" 것들이라 눈으로 찾게 두면 또 놓친다.
 *  **경고에는 반드시 숫자와 문턱을 같이 적는다** -- "붕괴 의심" 만 띄우면 다음
 *  사람이 판단을 못 한다.  라벨은 영어, 근거는 한국어다.
 *
 *  문턱의 출처는 실제로 겪은 값이다:
 *    EV >= 0.99 + approx_kl < 0.001   1 억 4천만 스텝을 날린 무늬
 *    entropy_true / ln(행동 수) < 0.25  탐색 붕괴 (0.02 까지 고갈된 적이 있다)
 *    timeout 비율 >= 0.99             10 억 스텝 내내 격추 0
 *    min_range ≈ spawn separation     두 기체가 서로 안 만난다 (609.7 vs 609.6)
 *    ent_coef 가 범위 끝에 붙음        제어기가 제어기가 아니다
 */
/** 🔴 **잴 수 없는 것을 "이상 없음" 으로 세면 안 된다** (2026-09-18).
 *
 *  전에는 걸린 것이 없으면 무조건 "아는 고장 무늬 6 가지에 걸린 것이 없다" 고
 *  적었다.  그런데 착취자 실행에는 판 기록이 아예 없어 `min_range` 무늬는
 *  **재 볼 수조차 없고**, 옛 실행에는 `ent_coef_range` 같은 설정 칸이 없어
 *  제어기 무늬도 못 본다.  안 재 본 것을 "이상 없음" 에 더하면 그 배지가
 *  **화면에서 가장 크게 하는 거짓말**이 된다.
 *
 *  그래서 검사마다 **재 봤나 / 왜 못 쟀나**를 같이 돌려준다.  배지는 확인한
 *  수와 못 잰 수를 갈라 적는다 -- 분모를 적는 규칙과 같은 이야기다. */
function checks(ups, eps, meta) {
  const out = [];
  //: 못 잰 검사 -- `{tag, why}`.  배지가 이유까지 적는다.
  out.skipped = [];
  const add = (lv, tag, why) => out.push({lv, tag, why});
  /** 검사 하나를 못 쟀다고 적는다.  **이유 없이는 안 적는다** -- "못 쟀다" 만
   *  띄우면 배선이 끊긴 것인지 원래 없는 것인지 화면에서 못 가린다. */
  const skip = (tag, why) => out.skipped.push({tag, why});
  if (!ups.length) {
    for (const [tag, why] of CHECK_LIST) skip(tag, `progress.json 줄 없음 (필요: ${why})`);
    return out;
  }

  // 창은 iteration 으로 잡는다 (`tailOf`).  `train/*` 은 매 줄에 있고
  // `rollout/*` 은 띄엄띄엄해서 창을 다르게 준다.
  const ev = tailOf(ups, "train/explained_variance", 20);
  const kl = tailOf(ups, "train/approx_kl", 20);
  if (!(ev.length && kl.length)) {
    skip("가치 헤드 포화", `최근 20 이터에 ` +
      `${!ev.length ? "train/explained_variance" : "train/approx_kl"} 없음`);
  }
  if (ev.length && kl.length) {
    const e = avg(ev), k = avg(kl);
    if (e >= 0.99 && k < 0.001) {
      add("bad", "가치 헤드 포화",
          `explained_variance ${e.toFixed(4)} ≥ 0.99 · approx_kl ` +
          `${k.toExponential(1)} < 0.001 · ${span(kl)} 평균`);
    }
  }
  const tkl = +meta.target_kl;
  if (!(kl.length && isFinite(tkl))) {
    skip("approx_kl 목표 초과", !kl.length
      ? "최근 20 이터에 train/approx_kl 없음"
      : "run.json: target_kl 없음");
  }
  if (kl.length && isFinite(tkl) && avg(kl) > tkl * 1.5) {
    add("warn", "approx_kl 목표 초과",
        `approx_kl ${avg(kl).toFixed(4)} = target_kl ${tkl} 의 ` +
        `${(avg(kl) / tkl).toFixed(1)}배 · ${span(kl)} 평균`);
  }

  const A = actionsOf(meta);
  const ent = tailOf(ups, "train/entropy_true", 20);
  if (!(A && ent.length)) {
    skip("탐색 붕괴", !A
      ? "run.json: policy 에서 행동 수를 못 읽음 — ln A 눈금 없음"
      : "최근 20 이터에 train/entropy_true 없음");
  }
  if (A && ent.length) {
    const lnA = Math.log(A), r = avg(ent) / lnA;
    if (r < 0.25) {
      add("bad", "탐색 붕괴",
          `entropy_true ${avg(ent).toFixed(3)} = ln${A} ${lnA.toFixed(3)} 의 ` +
          `${(100 * r).toFixed(0)}% · 문턱 25% · ${span(ent)} 평균`);
    }
  }

  const rng = meta.ent_coef_range;
  const ec = tailOf(ups, "train/ent_coef", 30);
  if (!(Array.isArray(rng) && rng.length === 2 && ec.length >= 5)) {
    skip("ent_coef 끝에 붙음", !(Array.isArray(rng) && rng.length === 2)
      ? "run.json: ent_coef_range 없음"
      : `최근 30 이터에 train/ent_coef k=${ec.length} (5 필요)`);
  }
  if (Array.isArray(rng) && rng.length === 2 && ec.length >= 5) {
    const at = (x, e) => Math.abs(x - e) <= Math.abs(e) * 0.02;
    const pin = ec.every(x => at(x, rng[0])) ? ["하한", rng[0]]
      : ec.every(x => at(x, rng[1])) ? ["상한", rng[1]] : null;
    if (pin) {
      add("warn", `ent_coef ${pin[0]}에 붙음`,
          `ent_coef = ${pin[1]} (${pin[0]}) · ${span(ec)} · ` +
          `ent_target ${meta.ent_target ?? "?"}`);
    }
  }

  // 교전이 아예 안 일어나는가.  모집단(rollout/*)이 있으면 그것으로, 없으면
  // 판 길이가 시간초과 상한에 붙어 있는지로 본다.  **판 수로 가중**한다 --
  // 판 1 개짜리 이터와 판 1,024 개짜리 이터를 같은 무게로 세면 안 된다.
  const to = popTail(ups, "rollout/timeout_rate");
  const wr = popTail(ups, "rollout/win_rate");
  const len = popTail(ups, "rollout/ep_len_mean");
  const cap = (meta.t_max || 0) * (meta.decision_hz || 0);
  const enough = t => t && (t.eps === null ? t.k >= 3 : t.eps >= 100);
  if (!enough(to) && !(enough(wr) && cap && len)) {
    skip("교전 없음", !to && !wr
      ? "rollout/timeout_rate · rollout/win_rate 없음"
      : !cap
      ? "rollout/*_rate 부족 · run.json: t_max·decision_hz 없음"
      : "창 안 rollout/*_rate n < 100");
  }
  if (enough(to) && to.v >= 0.99) {
    add("bad", "교전 없음",
        `timeout_rate ${(100 * to.v).toFixed(1)}% ≥ 99% · ${popSpan(to)}`);
  } else if (enough(wr) && wr.v === 0 && cap && len && len.v >= cap * 0.99) {
    add("bad", "교전 없음",
        `win_rate 0 · ${popSpan(wr)} · ep_len_mean ` +
        `${Math.round(len.v).toLocaleString()} ≈ 시간초과 상한 ` +
        `${Math.round(cap).toLocaleString()}`);
  }

  // 두 기체가 서로 안 만나는가.  판 기록은 잘린 표본이지만 **편향이 이쪽으로
  // 유리하다** -- 잘림은 짧은 판(=접근한 판)을 과대표집하므로, 이 표본에서도
  // 최근접이 스폰 간격이면 모집단은 더하다.  그 사정을 근거에 적는다.
  const sep = +meta.separation_m;
  const mr = eps.slice(-100).map(r => +r.min_range).filter(isFinite);
  if (!(isFinite(sep) && sep > 0 && mr.length >= 10)) {
    skip("두 기체가 안 만남", !(isFinite(sep) && sep > 0)
      ? "run.json: separation_m 없음"
      : `최근 100 판에 min_range n=${mr.length} (10 필요)`);
  }
  if (isFinite(sep) && sep > 0 && mr.length >= 10) {
    const m = mr.slice().sort((a, b) => a - b)[mr.length >> 1];
    if (m <= sep * 1.02 && m >= sep * 0.9) {
      add("bad", "두 기체가 안 만남",
          `min_range 중앙값 ${m.toFixed(1)} m ≈ separation_m ${sep.toFixed(1)} m · ` +
          `최근 ${mr.length} 판`);
    }
  }
  return out;
}

function drawHealth(ups, eps, meta, iters) {
  const host = $("health");
  if (!host) return;
  const got = checks(ups, eps, meta);
  const skipped = got.skipped || [];
  const done = CHECK_N - skipped.length;
  const esc = s => String(s).replace(/"/g, "&quot;").replace(/\*\*/g, "");
  const bits = got.map(c =>
    `<span class="chk ${c.lv}" title="${esc(c.why)}">` +
    `<b>${c.tag}</b>${c.why.replace(/\*\*/g, "")}</span>`);
  if (!got.length) {
    // 🔴 **확인한 수와 못 잰 수를 갈라 적는다.**  전에는 못 잰 것까지 더해
    // "6 가지에 걸린 것이 없다" 고 했다 -- 재 보지도 않은 것을 "이상 없음" 으로
    // 센 셈이고, 그것이 이 화면에서 가장 크게 하던 거짓말이었다.
    bits.unshift(`<span class="chk ok"><b>아는 고장 무늬 없음</b>` +
      `<b>${done}/${CHECK_N}</b> 확인 · @이터 ${iters.toLocaleString()}</span>`);
  }
  // 🔴 못 잰 검사는 **따로, 이유와 함께** 적는다.  숨기면 "6 가지 다 봤다" 로
  // 읽히고, 초록으로 적으면 "이상 없음" 으로 읽힌다 -- 둘 다 안 된다.
  if (skipped.length) {
    const why = skipped.map(s => `${s.tag} — ${s.why}`).join("\n");
    bits.push(`<span class="chk none" title="${esc(why)}">` +
      `<b>못 잼</b><b>${skipped.length}/${CHECK_N}</b> ` +
      `${skipped.map(s => s.tag).join(" · ")}</span>`);
  }
  const html = bits.join("");
  if (host.dataset.sig !== html) { host.dataset.sig = html; host.innerHTML = html; }
}
//: `checks` 가 보는 무늬 수.  "이상 없음" 이 무엇을 확인한 것인지 적으려고 센다.
//: 🔴 `CHECK_LIST` 와 **길이가 같아야 한다** -- 둘이 어긋나면 배지의 분모가 틀린다.
const CHECK_N = 6;
/** 무늬 이름과 그 검사가 **무엇을 필요로 하는가**.  진행 기록이 아예 없을 때
 *  "전부 못 쟀다" 를 이유까지 붙여 적으려고 둔다 (`checks` 의 첫 갈래). */
const CHECK_LIST = [
  ["가치 헤드 포화", "train/explained_variance · train/approx_kl"],
  ["approx_kl 목표 초과", "train/approx_kl · target_kl"],
  ["탐색 붕괴", "train/entropy_true · 행동 수"],
  ["ent_coef 끝에 붙음", "train/ent_coef · ent_coef_range"],
  ["교전 없음", "rollout/*_rate"],
  ["두 기체가 안 만남", "min_range · separation_m"],
];

/** 학습이 시작된 뒤 흐른 시간 [s].
 *
 *  SB3 의 time/time_elapsed 는 learn() 을 다시 부를 때마다 0 으로 돌아가므로 쓰지
 *  않는다.  meta.started 부터 "마지막으로 기록이 남은 시각"까지로 잰다 -- 실행
 *  폴더의 mtime 과 마지막 판의 ts 중 늦은 쪽이다.  끝난 실행에서 벽시계를 쓰면
 *  보고 있는 동안 경과가 계속 늘어난다. */
function elapsed() {
  const {meta, eps} = curCut();
  // `run.json` 은 **재개할 때마다 다시 쓰인다** -- `started` 는 "이번 구간 시작"
  // 이다.  그대로 쓰면 407 iteration / 19 억 스텝짜리 실행이 "2분 0초" 로 뜬다
  // (실측).  기록에 남은 가장 이른 흔적(첫 판의 ts)까지 끌어올려 하한을 잡고,
  // 그래도 앞 구간은 빠지므로 카드 부제에 그렇게 적는다.
  // 🔴 그 흔적을 **판 기록에서만** 찾으면 착취자에서 다시 쪼그라든다 -- 착취자에는
  // 판 기록이 아예 없어 `started`(= 이번 재개) 하나만 남고, 같은 프로세스인데
  // Main 18h 11m / 착취자 15m 17s 로 갈라졌다 (실측).  서버가 실행 줄에
  // `first_ts` 를 실어 주고 (`server._first_ts`) 착취자는 Main 것을 빌려 쓴다.
  const row = S.runs.find(r => r.name === S.run) || {};
  const seen = Math.min(...[eps.length ? eps[0].ts || 0 : 0, +row.first_ts || 0]
    .filter(x => x > 0)) || 0;
  const t0 = Math.min(...[meta.started || startedFromName(S.run), seen]
    .filter(x => x > 0)) || 0;
  const lastEp = eps.length ? eps[eps.length - 1].ts || 0 : 0;
  // 과거 시점을 보는 중이면 그때까지의 시간이다 -- 폴더 mtime(=마지막 기록)은 안 쓴다.
  // 판 기록이 없는 실행(착취자)은 그 시점의 시각을 알 길이 없어 `-` 로 둔다.
  const end = S.cursor !== null ? lastEp : Math.max(lastEp, row.mtime || 0);
  return {
    v: (t0 && end) ? Math.max(0, end - t0) : 0,
    // **어디서부터 잰 것인가.**  카드 부제가 이 값을 적는다 -- "언제부터" 가 없는
    // 경과 시간은 이 저장소에서 이미 한 번 사람을 헛짚게 했다 ("2분 0초").
    from: !t0 ? "none"
      : (seen > 0 && seen < (meta.started || Infinity)) ? "record" : "started",
    // 과거 시점인데 판 기록이 없어 못 재는 자리 (착취자 + 커서)
    blind: S.cursor !== null && !eps.length,
  };
}

/** run.json 에 started 가 없는 옛 실행 폴더는 이름에서 시작 시각을 읽는다
 *  -- `s<시드>_<YYYYMMDD>-<HHMMSS>` (viewer/README.md "기록 파일"). */
function startedFromName(name) {
  const m = /_(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})/.exec(name || "");
  return m ? new Date(+m[1], +m[2] - 1, +m[3], +m[4], +m[5], +m[6]).getTime() / 1000 : 0;
}

const dur = s => s < 1 ? "-"
  : s < 60 ? `${Math.round(s)}초`
  : s < 3600 ? `${Math.floor(s / 60)}분 ${Math.round(s % 60)}초`
  : `${Math.floor(s / 3600)}시간 ${Math.round((s % 3600) / 60)}분`;

// ---------------------------------------------------------------- 곡선

/** 롤아웃 크기 -- 이터레이션 하나가 모으는 타임스텝 = n_steps x 환경 수
 *  (지금 설정은 128 x 4 = 512).  둘 중 하나라도 run.json 에 없으면 0 = 환산 불가. */
function rolloutOf(name) {
  const r = S.runs.find(x => x.name === name);
  if (r && +r.rollout > 0) return +r.rollout;        // 서버가 직접 준다
  const m = (S.data.get(name) || {}).meta || {};     // 옛 응답이면 run.json 에서
  const n = +m.n_steps, k = +m.n_runners;
  return n > 0 && k > 0 ? n * k : 0;
}

/** 지금 쓰는 x 축.  겹친 실행 중 하나라도 롤아웃 크기를 모르면 통째로 타임스텝
 *  축으로 돌아간다 -- 실행마다 다른 축을 쓰면 겹쳐 놓은 그림이 거짓말이 된다. */
function xAxis() {
  const names = active();
  const ready = names.length && names.every(n => S.data.has(n) && rolloutOf(n) > 0);
  if (S.xax === "iter" && ready) return {mode: "iter", label: "iteration"};
  // 🔴 **타임스텝 축이 없는 기록은 타임스텝 축으로 못 돌아간다** (2026-09-19).
  // `upSeries` 는 그 축에서 `time/total_timesteps ?? 0` 을 x 로 쓰므로, 그 칸이
  // 한 줄도 없는 기록(실험 실행이 그럴 수 있다)에서는 **모든 점이 x=0 에 겹쳐**
  // 곡선이 세로선 하나가 된다 -- 비어 보이지도 않고 그냥 틀린 그림이다.
  // 그럴 때는 이터 축(줄 번호)으로 간다.  `noStep` 이면 화면에 그렇게 적는다.
  const noStep = names.length && names.every(n => {
    const d = S.data.get(n);
    return d && d.ups.length && !d.ups.some(r => isFinite(r["time/total_timesteps"]));
  });
  if (noStep) return {mode: "iter", label: "iteration", noStep: true};
  return {mode: "step", label: "total_timesteps"};
}

/** 누적 타임스텝 -> 지금 축.  SB3 의 time/iterations 는 learn() 을 다시 부를
 *  때마다 1 부터 세므로 쓰지 않는다 -- 누적 이터레이션은 기록된 로그 줄 수이고,
 *  그 값은 total_timesteps / 롤아웃 크기 와 같다. */
const xOf = (step, ax, k) => ax.mode === "iter" && k ? step / k : step;

function drawCharts(redrawn) {
  const host = $("charts");
  const ax = xAxis();
  const names = active();
  const multi = names.length > 1;

  if (!host.dataset.built) {
    host.dataset.built = "1";
    // 칸마다 **어느 묶음인가**를 달아 둔다.  묶음이 통째로 비면 아래에서
    // 한 줄로 접는데 (`collapseGroups`), 그러려면 묶음 제목과 그 칸들을
    // 짝지을 수 있어야 한다.  `gi` 는 그 묶음을 연 `c.g` 칸의 번호다.
    let gi = -1;
    host.innerHTML = CHARTS.map((c, i) => {
      if (c.g) gi = i;
      // 🔴 **제목은 표준 용어, 출처 키는 툴팁.**  키를 제목에 달고 다니면 화면이
      // 난잡해지고, "SB3 키 이름이 틀렸다" 는 한 번 알면 되는 사실이다.
      // 키가 없는 칸(판 기록 계열)은 `tip` 을 직접 적어 둔다.
      const tip = (c.tip || c.s.map(x => x.k).filter(Boolean).join(" · "))
        .replace(/"/g, "&quot;");
      return (c.g ? `<h2 class="cgroup" id="g${i}" data-grp="${i}"></h2>` : "") + `
      <div class="chart${c.src === "ep" ? " sample" : ""}" data-grp="${gi}">
        <h3${tip ? ` title="${tip}"` : ""}>${c.t}<span class="u">${
          c.u2 ? `왼 ${c.u} · 오 ${c.u2}` : c.u}</span></h3>
        <canvas id="c${i}"></canvas>
        <div class="legend" id="l${i}"></div>
        <div class="curval" id="v${i}"></div>
        <div class="curval" id="w${i}"></div>
      </div>`;
    }).join("");
    // 제목은 `textContent` 로 넣는다 (`c.g` 에 `<`/`&` 가 들어가도 안 깨진다).
    CHARTS.forEach((c, i) => { if (c.g) setText($(`g${i}`), c.g); });
    S.legSig = "";
  }

  // 에피소드 기록으로 그리는 그래프는 첫 에피소드가 끝나기 전까지 **정상적으로**
  // 비어 있다.  그 사실을 칸 안에 적는다 -- 안 적으면 배선 고장으로 읽힌다.
  const r0 = S.runs.find(r => r.name === S.run);
  const left = r0 && !r0.games && r0.first_ep_it
    ? Math.max(0, r0.first_ep_it - (r0.updates || 0)) : null;
  // 착취자는 판 기록이 **영영** 없다.  "몇 이터 더 기다려라" 가 아니라 "없다" 다.
  const ex = expOf(S.run);

  // 겹친 실행들의 롤아웃 크기가 다르면 각자의 값으로 환산한다 -- 그래야 같은 x 축이다
  const ks = [...new Set(names.map(rolloutOf))];
  const k0 = rolloutOf(S.run);
  // 되감긴 줄이 있으면 그 사실을 축 옆에 적는다.  안 적으면 "왜 이터 수가
  // 학습 로그와 다르냐" 를 화면만 보고는 알 수 없다.
  const rw = (S.data.get(S.run) || {}).rewound || 0;
  setText($("xax-note"),
    (ax.mode !== "iter" ? ""
      : ks.length > 1 ? `롤아웃 ${ks.map(k => k.toLocaleString()).join(" / ")}`
      : k0 ? `1 이터 = ${k0.toLocaleString()} 스텝` : "") +
    (rw ? `  ·  되감긴 ${rw} 줄 뺌` : "") +
    // 착취자는 실행 도중에 붙는다.  x 축은 **Main 과 같은 이터 눈금**이라
    // (서버가 `time/iterations` 로 자리를 맞춘다) 곡선이 왼쪽 끝에서 시작하지
    // 않는다 -- 그 사실을 안 적으면 "기록이 잘렸다" 로 읽힌다.
    (ex && ex.first_it
      ? `  ·  착취자는 이터 ${ex.first_it.toLocaleString()} 부터 · Main 축` : "") +
    // 실험 실행이 `time/total_timesteps` 를 안 남기면 타임스텝 축이 없다.
    // 조용히 이터 축으로 가지 않고 그렇게 적는다.
    (ax.noStep ? "  ·  이 실행에 time/total_timesteps 없음 — 이터 축만"
      : "") +
    labKeyNote());

// 범례는 고른 실행이 바뀔 때만 다시 짓는다.
  //
  // 🔴 **접힘 상태도 서명에 넣는다.**  범례는 어떤 계열이 자리를 내줬는지
  // (`legendHtml` 의 `gave`) 를 보고 짓는데, 실행을 갈아탄 **직후에는 그 기록이
  // 아직 안 받아져 있다** -- 그때 지은 범례가 그대로 굳어 버린다 (실측: 새
  // 기록으로 갈아탄 순간 이름표가 `timeout` 까지 일곱 개였다가, 새로고침하면
  // 여섯 개가 됐다).  `?` -> `s`/`p` 로 한 번 바뀌므로 다시 짓는 것은 한 번뿐이다.
  const foldSig = CHARTS.map(c => {
    const sp = c.s.find(x => x.split);
    if (!sp) return "";
    return names.map(n => {
      const d = S.data.get(n);
      return d ? (splitOff(sp, d) ? "s" : "p") : "?";
    }).join("");
  }).join(",");
  const legSig = names.join("|") + `|${multi}|${foldSig}`;
  const rebuild = legSig !== S.legSig;
  if (rebuild) S.legSig = legSig;

  // 커서 -- 겹쳐 봐도 "같은 이터레이션"을 가리킨다.  타임스텝 축이고 실행마다
  // 롤아웃 크기가 다르면 x 가 갈라지므로 실행 색으로 각각 긋는다.
  const N = curIter();
  const cursor = [];
  for (const n of names) {
    const x = ax.mode === "iter" ? N : N * (rolloutOf(n) || 0);
    if (!x) continue;
    const hit = cursor.find(u => Math.abs(u.x - x) < 1e-9);
    if (hit) hit.only = false; else cursor.push({x, c: runColor(n), only: true});
  }
  const oneCursor = cursor.length === 1;

  //: 이 기록에 `rollout/*` 이 **한 줄이라도** 있나.  착취자 기록에도 이제 있다
  //: (`train_gpu` 의 "착취자의 `rollout/*`" 블록) -- 없다고 단정하는 안내문이
  //: 아래에서 이 값을 본다.
  const d0 = S.data.get(S.run);
  const hasRollout = !!(d0 && d0.ups.some(
    r => Object.keys(r).some(k => k.startsWith("rollout/"))));

  const empties = [];                    // 칸마다 점이 하나도 없나
  CHARTS.forEach((c, i) => {
    if (rebuild) $(`l${i}`).innerHTML = legendHtml(c, multi, names);
    const series = chartSeries(c, ax, names, multi);
    empties[i] = !series.some(s => s.pts && s.pts.length);
    const refs = refsOf(c);
    plot($(`c${i}`), series, refs, c,
         cursor.map(u => ({x: u.x, c: oneCursor ? INK.cursor : u.c})));
    setText($(`v${i}`), readout(series, ax, multi, N));
    // 칸 아래 한 줄 -- 왜 비어 있는지, 왜 기준선이 없는지
    const note = [];
    if (left !== null && c.src === "ep") {
      note.push(`첫 판까지 ~${left} 이터`);
    }
    // **띄엄띄엄한 계열을 말해 준다.**  `rollout/died_rate` 처럼 나중에 추가된
    // 키는 옛 줄에 없어서, 선이 오른쪽 끝에만 있는데도 아무 설명이 없었다.
    const thin = c.src === "up" ? coverage(c) : [];
    // 착취자 기록에 `rollout/*` 이 통째로 없던 시절의 안내.  계열마다 "이 기록에
    // 없다" 를 네 줄 늘어놓는 대신 이유를 한 줄로 적는다.
    //
    // 🔴 **이제 착취자도 `rollout/*` 를 남긴다** (2026-09-18).  그래서 이 안내를
    // 조건 없이 붙이면 화면이 거짓말을 한다 -- 실측: `rollout/decided_win` 이
    // 빈 것은 기록이 없어서가 아니라 **그 이터에 판정난 판(kill+died)이 0** 이라
    // 그 줄만 안 찍힌 것이었는데, 칸 아래에는 "착취자에는 판 기록이 없다" 가
    // 붙어 있었다.  같은 파일의 다른 `rollout/*` 은 멀쩡히 그려지는 중이었다.
    // 그래서 **`rollout/*` 이 한 줄도 없을 때만** 이 이유를 댄다.
    const allGone = ex && !hasRollout
      && thin.length && thin.length === c.s.filter(s => s.k).length
      && thin.every(t => t.includes("기록 없음"));
    if (allGone) {
      note.push(`${c.s[0].k.split("/")[0]}/* 가 progress_exp_*.json 에 없음`);
    } else if (thin.length) note.push(thin.join(" · "));
    if (refs.miss.length) {
      note.push(`기준선 없음 — run.json: ${refs.miss.join(", ")} 없음`);
    }
    // 최대 선회율 칸: 이 실행 최고 기록 (11-26 사용자)
    if (c.s.some(x => x.k === "rollout/max_turn_dps_high") && d0) {
      let bh = null, bi = null, bm = null;
      for (const r of d0.ups) {
        const h = +r["rollout/max_turn_dps_high"], m = +r["rollout/max_turn_dps_mean"];
        if (isFinite(h) && (bh === null || h > bh)) { bh = h; bi = r["time/iterations"]; }
        if (isFinite(m) && (bm === null || m > bm)) bm = m;
      }
      if (bh !== null) note.push(`최고 ${bh.toFixed(2)} 도/초 (이터 ${bi ?? "-"}) · 판 평균 최고 ${bm === null ? "-" : bm.toFixed(2)}`);
    }
    // 고도 칸: 이 실행 최저 · 최고 기록 (11-26 사용자 "최소 · 최대 고도, 평균 말고")
    for (const [key, word, better] of [["rollout/min_alt_ft_low", "최저", (v, b) => v < b],
                                       ["rollout/max_alt_ft_high", "최고", (v, b) => v > b]]) {
      if (!c.s.some(x => x.k === key) || !d0) continue;
      let bv = null, bi = null;
      for (const r of d0.ups) {
        const v = +r[key];
        if (isFinite(v) && v > 0 && (bv === null || better(v, bv))) { bv = v; bi = r["time/iterations"]; }
      }
      if (bv !== null) {
        const dv = Math.round(bv - 20000);
        note.push(`${word} ${dv >= 0 ? "+" : ""}${dv.toLocaleString()} ft (${Math.round(bv).toLocaleString()} ft, 이터 ${bi ?? "-"})`);
      }
    }
    setText($(`w${i}`), note.join(" · "));
  });
  // 🔴 **접고 나면 한 번 더 그린다.**  `plot` 은 그리는 순간의 `clientWidth` 로
  // 캔버스 크기를 잡는데, 칸 여섯 개가 사라지면 세로 스크롤바가 없어지면서
  // 화면 폭과 칸 폭이 같이 바뀐다 -- 방금 그린 그림이 통째로 어긋난다 (실측:
  // 착취자로 갈아탄 직후 곡선 칸이 전부 빈 사각형이었다).  접힘 상태가 **바뀐
  // 때만** 다시 돈다.  두 번째 판에서는 바뀐 것이 없으므로 여기서 멈춘다.
  if (collapseGroups(empties) && !redrawn) drawCharts(true);
}

/** 실험 실행(`labs`)이 남긴 **이 뷰어가 안 그리는 키**를 한 줄로 적는다.
 *
 *  🔴 **왜 필요한가.**  곡선 칸은 `CHARTS` 에 박힌 SB3 키만 본다.  실험 쪽이
 *  `om` · `bank` 처럼 자기 이름으로 찍으면 화면은 **아무 말 없이 전부 빈칸**이
 *  되고, 그것은 "기록이 없다" 와 구별이 안 된다.  기록은 있고 이름이 다를
 *  뿐이라는 사실과 **어떤 이름이 있는지**를 적어 주면, 실험 쪽이 규약
 *  (`viewer/README.md` 의 labs 절)에 맞춰 이름만 바꾸면 된다.
 *
 *  실험 실행에서만 적는다 -- 본학습에서 모르는 키가 나오면 그것은 이 파일이
 *  따라가야 할 변화이지 화면에 적을 안내가 아니다. */
function labKeyNote() {
  if (!labOf(S.run)) return "";
  const d = S.data.get(S.run);
  if (!d || !d.ups.length) return "";
  const known = new Set();
  for (const c of CHARTS) for (const s of c.s) if (s.k) known.add(s.k);
  for (const k of ["time/total_timesteps", "time/iterations", "time/fps"]) known.add(k);
  const seen = new Set();
  for (const r of d.ups) {
    for (const k of Object.keys(r)) {
      if (!known.has(k) && isFinite(r[k])) seen.add(k);
    }
  }
  if (!seen.size) return "";
  const list = [...seen].sort();
  return `  ·  안 그리는 실험 키: ${list.slice(0, 8).join(", ")}` +
         (list.length > 8 ? ` 외 ${list.length - 8} 개` : "");
}

/** 🔴 **통째로 빈 묶음은 한 줄로 접는다** (2026-09-18).
 *
 *  착취자를 고르면 `Episode log` 여섯 칸이 전부 빈다 (판 기록이 좌석에 없다).
 *  빈 칸도 자리는 그대로 먹으므로 화면의 절반이 눈금만 있는 사각형이 되고,
 *  정작 봐야 할 칸이 그만큼 아래로 밀린다.  **없는 것을 크게 보여 줄 이유가 없다** --
 *  제목 줄에 "몇 칸이 왜 비었는지" 를 적고 칸은 감춘다.
 *
 *  🔴 **감추는 것은 묶음이 통째로 빌 때뿐이다.**  칸 하나가 비는 것은 뜻이 있는
 *  정보다 (배선이 끊겼거나 아직 값이 없다는 뜻) -- 그건 그대로 둔다.
 *
 *  돌려주는 것: **접힘 상태가 바뀌었나.**  바뀌면 부르는 쪽이 다시 그려야 한다
 *  (칸이 사라지면 폭이 바뀌어 방금 그린 캔버스가 어긋난다). */
function collapseGroups(empties) {
  let changed = false;
  //: 묶음 번호 -> [그 묶음 칸들의 번호]
  const of = new Map();
  CHARTS.forEach((c, i) => {
    const g = +$(`c${i}`).closest(".chart").dataset.grp;
    (of.get(g) || of.set(g, []).get(g)).push(i);
  });
  for (const [g, ids] of of) {
    const gone = ids.every(i => empties[i]);
    const h = $(`g${g}`);
    if (h) {
      // 🔴 이유는 **일반적인 것만** 적는다.  "착취자에는 판 기록이 없다" 를
      // 여기 박으면 `Throughput` 처럼 판과 무관한 묶음에도 그 이유가 붙는다
      // (실측: 옛 착취자 기록에서 `time/fps` 칸이 그렇게 접혔다).
      // 🔴 판 기록으로 그리는 묶음은 서버 상한에서 **잘린 창**일 수 있다.
      // 이 줄이 그 묶음의 유일한 머리글이라 잘림은 여기 적혀야 한다.
      const isEp = CHARTS[g].src === "ep";
      const cut = isEp ? epsCutNote() : "";
      // 🔴 **접힌 이유를 구체적으로 적을 수 있는 자리에서는 적는다.**  판 기록으로
      // 그리는 묶음이 착취자 실행에서 비는 것은 "이 기록에 값이 없다" 가 아니라
      // **영영 없다**는 뜻이다 -- 앞엣말로 두면 사람이 기다린다.  다른 묶음
      // (`Throughput` 등)에는 이 이유를 붙이면 안 되므로 `src === "ep"` 로 가른다.
      // 실험 실행은 본학습이 아니라 **처음부터 안 남기는 칸**이 있다.
      // "not logged" 만 적으면 "아직" 으로 읽혀 사람이 기다린다.
      const whyGone = labOf(S.run) ? "실험 실행 — 기록 안 함 (viewer/README.md · labs 참고)"
        : "기록 없음";
      setText(h, CHARTS[g].g +
        (cut ? `  —  ⚠ ${cut}` : "") +
        (gone ? `  —  빈 칸 ${ids.length} 개 접음 (${whyGone})` : ""));
      h.classList.toggle("empty", gone);
    }
    for (const i of ids) {
      const box = $(`c${i}`).closest(".chart");
      if (box.classList.contains("collapsed") !== gone) changed = true;
      box.classList.toggle("collapsed", gone);
    }
  }
  return changed;
}

/** 진행 기록 계열이 몇 줄에나 있나.  **모든 이터에 있는 것이 아니다.**
 *
 *  `rollout/*` 은 그 이터에 끝난 판이 있을 때만 찍히고, `rollout/died_rate` 처럼
 *  나중에 추가된 키는 그 전 줄에 아예 없다 (g0probe: win_rate 57 줄 / died_rate
 *  11 줄 / 407 줄 중).  그래서 선이 오른쪽 끝에만 있는데 화면은 아무 말이 없었다. */
function coverage(c) {
  const d = S.data.get(S.run);
  if (!d || !d.ups.length) return [];
  // 🔴 분모는 **값이 실린 줄 수**다.  착취자는 실행 도중(이터 4,129)에 붙어서
  // 그 앞 구간이 통째로 빈 줄인데, 전체 줄 수로 나누면 멀쩡한 계열이 죄다
  // "331/4,485 에만 있다" 로 뜬다 (칸마다 그 줄이 붙으면 진짜 경고가 묻힌다).
  const n = d.ups.reduce((a, r) => a + (Object.keys(r).length ? 1 : 0), 0) || d.ups.length;
  const got = k => d.ups.reduce((a, r) => a + (isFinite(r[k]) ? 1 : 0), 0);
  const out = [];
  // 🔴 **옛 실행 호환** (2026-09-18).  가른 셋이 **통째로** 없는 기록에서는
  // "없다" 를 세 줄 늘어놓는 대신 무엇이 왜 없는지를 한 줄로 적고, 뭉친 키가
  // 대신 그려지고 있다는 사실까지 적는다.  0 으로 찍지 않는다 -- 없는 것은
  // 없다고 말한다.
  const sp = c.s.find(s => s.split);
  const folded = sp && sp.split.every(k => got(k) === 0) && got(sp.k) > 0;
  if (folded) {
    out.push(`이 실행에 ${sp.split.join(" · ")} 없음 — ` +
             `${sp.k} 를 나누지 않고 그림`);
  }
  for (const s of c.s) {
    if (!s.k) continue;
    if (folded && sp.split.includes(s.k)) continue;   // 위에서 한 줄로 적었다
    if (splitOff(s, d)) continue;                     // 가른 셋에 자리를 내줬다
    const g = got(s.k);
    if (g === 0) out.push(`${s.k} 기록 없음 (0/${n.toLocaleString()} 이터)`);
    else if (g < n * 0.9) {
      out.push(`${s.k} ${g.toLocaleString()}/${n.toLocaleString()} 이터`);
    }
  }
  return out;
}

/** 커서 지점의 점 -- x 가 커서 이하인 것 중 가장 오른쪽.  에피소드 기록은 여러
 *  환경이 끝나는 순서로 쌓여 x 가 완전히 단조롭지 않을 수 있으므로 끝까지 본다. */
function valueAt(pts, x) {
  let best = null;
  for (const p of pts) {
    if (p[0] <= x + 1e-9 && (!best || p[0] >= best[0])) best = p;
  }
  return best;
}

/** 커서 지점의 각 계열 값.  그 시점에 값이 없는 계열은 빼고, 겹쳐 보느라 줄이
 *  길어지면 앞에서 자른다 -- 읽으라고 두는 줄이지 전부 나열하는 줄이 아니다. */
function readout(series, ax, multi, N) {
  // 🔴 **한 실행만 볼 때는 12 다** (2026-09-18).  `Outcome rates` 가 여섯 줄이
  // 되면서 EMA 를 켜면 계열이 12 개가 되는데 상한이 8 이라 **`died`·`mutual`
  // 이 통째로 "+4 more" 뒤로 잘렸다** (실측 `g8split`).  칸의 주인공이 잘리면
  // 읽으라고 두는 줄이 아니다.  겹쳐 볼 때는 실행 수만큼 더 곱해지므로 8 그대로
  // 둔다 -- 거기서는 어차피 다 못 적고, 칸을 하나만 골라 보는 것이 맞다.
  const MAX = multi ? 8 : 12;
  const bits = [];
  for (const s of series) {
    const p = valueAt(s.pts, ax.mode === "iter" ? N : N * (rolloutOf(s.run) || 0));
    if (!p) continue;
    const v = p[1];
    const name = (multi ? `${shortRun(s.run)} ` : "") + s.l.replace(" (오른쪽)", "");
    // 🔴 띄엄띄엄한 계열은 **옛 값**이 찍힌다.  그대로 두면 "iteration 407 —
    // decided_win 1.00" 처럼 읽혀, 실제로는 이터 250 에서 멈춘 값을 지금 값으로
    // 믿게 된다.  몇 번째 이터의 값인지 같이 적는다.
    const old = ax.mode === "iter" && N - p[0] > 1 ? ` @이터 ${Math.round(p[0])}` : "";
    bits.push(`${name} ${v === 0 ? "0"
      : fmt(v, Math.abs(v) >= 100 ? 1 : Math.abs(v) >= 1 ? 0.01 : 0.001)}${old}`);
  }
  const tail = bits.length > MAX ? ` · +${bits.length - MAX} 개 더` : "";
  return `이터 ${N.toLocaleString()} — ` +
         (bits.length ? bits.slice(0, MAX).join(" · ") + tail : "-");
}

/** 겹칠 때는 색 = 실행, 선 모양 = 계열.  하나만 볼 때는 원래대로 색 = 계열. */
function legendHtml(c, multi, names) {
  // 🔴 **자리를 내준 계열은 범례에서도 뺀다.**  선이 하나도 안 그려지는데
  // 이름표만 남으면 화면이 "그 값이 0 이다" 라고 거짓말을 한다 (뭉친
  // `timeout` 이 정확히 그 경우다 -- `splitOff`).  고른 실행 **전부**에서
  // 접혔을 때만 뺀다: 하나라도 그리는 실행이 있으면 이름표가 있어야 한다.
  // 자리(`j`)는 원래 번호를 그대로 들고 다닌다 -- 색과 선 모양이 `chartSeries`
  // 의 번호와 어긋나면 안 된다.
  const ds = names.map(n => S.data.get(n)).filter(Boolean);
  const sp = c.s.find(s => s.split);
  //: 이 계열이 이 기록에서 **자리를 내줬나.**  둘은 짝이다 -- 가른 셋이 있으면
  //: 합(`timeout`)을 감추고, 가른 셋이 없고 합만 있는 옛 기록에서는 반대로
  //: 가른 셋을 감춘다.  둘 다 없는 기록(`rollout/*` 이 통째로 없는 착취자
  //: 기록 등)에서는 **아무것도 감추지 않는다** -- 그때는 칸 아래 "not logged"
  //: 가 이유를 적는 것이 맞고, 이름표까지 없애면 무엇이 빠졌는지가 사라진다.
  const gave = (s, d) => s.split ? splitOff(s, d)
    : !!(sp && sp.split.includes(s.k)
         && !splitOff(sp, d) && d.ups.some(r => isFinite(r[sp.k])));
  const vis = c.s.map((s, j) => ({s, j}))
    .filter(({s}) => !(ds.length && ds.every(d => gave(s, d))));
  if (!multi) {
    const dual = c.s.some(s => s.ax === 2);
    return vis.map(({s, j}) => {
      const col = s.c || COLORS[j % COLORS.length];
      const tip = OUT_KO[s.l] ? ` title="${OUT_KO[s.l]}"` : "";
      return `<span${tip}><i style="background:${col}"></i>${s.l}` +
             `${dual && s.ax !== 2 ? " (왼쪽)" : ""}</span>`;
    }).join("");
  }
  const runs = names.map(n =>
    `<span title="${n}"><i style="background:${runColor(n)}"></i>${shortRun(n)}</span>`).join("");
  if (vis.length < 2) return runs + `<span class="only">${(vis[0] || {s: c.s[0]}).s.l}</span>`;
  const ser = vis.map(({s, j}) =>
    `<span><i class="ln ${DASH_CSS[j % DASH_CSS.length]}"></i>${s.l}</span>`).join("");
  return runs + `<span class="gap"></span>` + ser;
}

function chartSeries(c, ax, names, multi) {
  const out = [];
  for (const name of names) {
    const d = S.data.get(name);
    if (!d) continue;
    const base = c.src === "ep" ? epSeries(c, ax, d, name) : upSeries(c, ax, d);
    base.forEach((s, j) => {
      const common = {
        run: name,
        c: multi ? runColor(name) : s.c,
        dash: multi ? DASH[j % DASH.length] : ((s.ax || 1) === 2 ? [4, 3] : []),
      };
      if (S.ema <= 1 || s.pts.length < 2) { out.push({...s, ...common}); return; }
      // 점이 많으면 옅게 깐 원본이 화면을 꽉 채워 EMA 선을 덮는다 (판 2 만 개면 통짜 블록).
      if (s.pts.length <= RAW_UNDER) out.push({...s, ...common, faint: true});
      out.push({...s, ...common, l: `${s.l} (EMA${S.ema})`, pts: ema(s.pts, S.ema)});
    });
  }
  return out;
}

/** 기준선.  설정값은 반드시 /api/meta(= run.json)에서 읽는다 -- 화면에 숫자를
 *  박아 두면 설정을 바꿨을 때 조용히 어긋난다 (viewer/README.md "알아둘 것").
 *  실제로 `target_kl` 기준선이 0.02 로 박혀 있었고 진짜 값은 0.03 이었다.
 *
 *  `k` = meta.wez 의 키, `m` = run.json 최상위 키, `y` = 그 자체로 뜻이 있는 수
 *  (0.5 = 반반, 1 = explained_variance 의 이상값).  `tf` 는 축에 맞춘 변환.
 *
 *  **값이 없으면 선을 긋지 않는다.**  틀린 값을 자신 있게 긋는 것이 제일 나쁘다.
 *  대신 빠진 키 이름을 `.miss` 에 담아 보내 칸 아래에 적게 한다. */
function refsOf(c) {
  const meta = cur().meta || {};
  const w = meta.wez || {};
  const out = [];
  const miss = [];
  for (const r of c.ref || []) {
    const src = r.k !== undefined ? +w[r.k]
      : r.m !== undefined ? +meta[r.m]
      : r.f !== undefined ? +r.f(meta) : +r.y;
    if (!isFinite(src) || (r.f !== undefined && src === 0)) {
      if (r.k !== undefined || r.m !== undefined || r.f !== undefined) {
        miss.push(r.need ?? r.k ?? r.m);
      }
      continue;
    }
    const v = r.tf ? r.tf(src) : src;
    out.push({y: v, ax: r.ax || 1, c: r.c || INK.ref, l: r.l(v)});
  }
  out.miss = miss;
  return out;
}

/** 판 기록에서 (x, y) 점을 뽑는다.  판 행의 step 은 학습기 누적 스텝이다.
 *  이터 축으로 옮길 때는 진행 기록을 찾아 쓴다 (`iterOfStep`) -- 나눗셈은 틀린다. */
function epSeries(c, ax, d, name) {
  const eps = d.eps;
  return c.s.map((s, i) => {
    const col = s.c || COLORS[i % COLORS.length];
    const x = (r, j) => ax.mode === "iter"
      ? (iterOfStep(name, r.step ?? 0) ?? j + 1) : (r.step ?? j);
    if (c.kind === "rate") {
      const win = c.win || 50, pts = [];
      let hit = 0;
      eps.forEach((r, j) => {
        hit += s.f(r) ? 1 : 0;
        if (j >= win) hit -= s.f(eps[j - win]) ? 1 : 0;
        pts.push([x(r, j), hit / Math.min(j + 1, win)]);
      });
      return {l: s.l, c: col, pts, ax: s.ax};
    }
    const pts = [];
    eps.forEach((r, j) => {
      const v = s.f(r);
      if (v !== null && v !== undefined && isFinite(v)) pts.push([x(r, j), v]);
    });
    return {l: s.l, c: col, pts, ax: s.ax};
  });
}

/** SB3 업데이트 기록.  줄 하나가 업데이트 하나라 누적 이터는 줄 번호 + 1 이다
 *  (= total_timesteps / rollout).  time/iterations 는 learn() 을 다시 부를 때마다
 *  1 부터 세서 톱니가 되므로 쓰지 않는다. */
/** 이 계열이 **가른 계열에 자리를 내줬나.**
 *
 *  `s.split` 은 "이 키는 저 키들의 합" 이라는 뜻이다.  가른 키가 이 기록에
 *  한 줄이라도 있으면 합까지 그리는 것은 **같은 판을 두 번 그리는 것**이라
 *  합 쪽을 접는다.  옛 실행에는 가른 키가 없으므로 그대로 그린다 -- 그래야
 *  옛 기록에서 시간초과가 화면에서 통째로 사라지지 않는다.
 *
 *  `isFinite(undefined)` 는 false, `isFinite(null)` 은 **true** 다.  없는 키는
 *  `undefined` 라 걸리지 않는다 (`coverage` 와 같은 검사). */
const splitOff = (s, d) => !!(s.split && s.split.some(
  k => d.ups.some(r => r[k] !== undefined && isFinite(r[k]))));

function upSeries(c, ax, d) {
  return c.s.map((s, i) => ({
    l: s.l || s.k,
    c: s.c || COLORS[i % COLORS.length],
    ax: s.ax,
    pts: splitOff(s, d) ? [] : d.ups
      .map((r, j) => [ax.mode === "iter" ? j + 1 : (r["time/total_timesteps"] ?? 0),
                      (r[s.k] === undefined || r[s.k] === null) ? undefined : r[s.k] - (s.off || 0)])
      .filter(p => p[1] !== undefined && isFinite(p[1])),
  }));
}

/** 눈금값을 사람이 읽을 수 있는 자리에서 끊는다 (1 / 2 / 5 x 10^n).
 *  간격(step)도 같이 돌려준다 -- 소수 자리는 값이 아니라 간격이 정해야 한다.
 *  (0.010 과 0.015 를 둘 다 "0.01" 로 찍으면 눈금이 두 번 같은 값이 된다.) */
function ticks(lo, hi, n) {
  const span = hi - lo;
  if (!isFinite(span) || span <= 0) return {v: [lo], step: 1};
  const raw = span / Math.max(1, n - 1);
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const k = raw / mag;
  const step = (k <= 1 ? 1 : k <= 2 ? 2 : k <= 5 ? 5 : 10) * mag;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) {
    out.push(+v.toPrecision(12));
    if (out.length > 12) break;
  }
  return {v: out, step};
}

/** 선 그래프 하나.  보조 y축(ax:2)은 따로 정규화해 오른쪽에 눈금을 붙인다. */
/** `Math.min(...arr)` 은 점이 수만 개면 인자 수 한계로 터진다 (EMA 를 켜면 계열이
 *  두 배라 더 빨리 닿는다).  접어서 구한다. */
//: EMA 를 켰을 때 원본을 같이 깔아 주는 점 수 상한
const RAW_UNDER = 1500;

const minOf = a => a.reduce((m, v) => (v < m ? v : m), Infinity);
const maxOf = a => a.reduce((m, v) => (v > m ? v : m), -Infinity);

function plot(cv, series, refs, c, cursor) {
  const w = cv.clientWidth, h = cv.clientHeight, dpr = devicePixelRatio || 1;
  if (!w || !h) return;
  cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
  const g = cv.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  g.font = "10px system-ui, sans-serif";

  const dual = series.some(s => (s.ax || 1) === 2 && s.pts.length);
  const pad = {l: 48, r: dual ? 48 : 14, t: 10, b: 22};
  const all = series.flatMap(s => s.pts);
  if (!all.length) {
    g.fillStyle = INK.dim;
    g.textAlign = "center";
    g.fillText(!S.loaded ? "불러오는 중..." : c.src === "ep" ? NO_EP : NO_ITER, w / 2, h / 2);
    return;
  }

  const xs = all.map(p => p[0]);
  let x0 = minOf(xs), x1 = maxOf(xs);
  if (x0 === x1) { x0 -= 1; x1 += 1; }
  const rng = ax => {
    const v = series.filter(s => (s.ax || 1) === ax).flatMap(s => s.pts.map(p => p[1]))
      .concat(refs.filter(r => r.ax === ax).map(r => r.y));   // 기준선도 보여야 한다
    if (!v.length) return [0, 1];
    let lo = minOf(v), hi = maxOf(v);
    if (lo === hi) { lo -= Math.abs(lo) * .1 + .5; hi += Math.abs(hi) * .1 + .5; }
    return [lo - (hi - lo) * .08, hi + (hi - lo) * .08];
  };
  const r1 = rng(1), r2 = rng(2);
  const X = x => pad.l + (w - pad.l - pad.r) * (x - x0) / (x1 - x0);
  const Y = (y, ax) => {
    const [lo, hi] = ax === 2 ? r2 : r1;
    return h - pad.b - (h - pad.t - pad.b) * (y - lo) / (hi - lo);
  };

  // 세로 격자 + x 눈금값.  격자는 다 긋되 글자는 겹치면 건너뛴다
  const tx = ticks(x0, x1, 5);
  g.strokeStyle = INK.grid; g.lineWidth = 1;
  g.fillStyle = INK.dim;
  g.textAlign = "center";
  let lastEnd = -1e9;
  for (const t of tx.v) {
    const x = Math.round(X(t)) + .5;
    if (x < pad.l - 1 || x > w - pad.r + 1) continue;
    g.beginPath(); g.moveTo(x, pad.t); g.lineTo(x, h - pad.b); g.stroke();
    const s = fmtStep(t, tx.step);
    const half = g.measureText(s).width / 2;
    const cx = Math.min(w - half - 2, Math.max(half + 2, x));
    if (cx - half > lastEnd + 8) { g.fillText(s, cx, h - 6); lastEnd = cx + half; }
  }

  // 가로 격자 + 왼쪽 눈금값 (0 선은 조금 밝게)
  g.textAlign = "right";
  const ty = ticks(r1[0], r1[1], 4);
  for (const t of ty.v) {
    const y = Math.round(Y(t, 1)) + .5;
    g.strokeStyle = Math.abs(t) < ty.step * 1e-6 ? INK.zero : INK.grid;
    g.beginPath(); g.moveTo(pad.l, y); g.lineTo(w - pad.r, y); g.stroke();
    g.fillStyle = INK.dim;
    g.fillText(fmt(t, ty.step), pad.l - 6, y + 3);
  }

  // 오른쪽 눈금값은 그 축을 쓰는 계열 색으로 (겹쳐 볼 때는 색이 실행이라 회색)
  if (dual) {
    g.textAlign = "left";
    g.fillStyle = INK.dim;
    const t2 = ticks(r2[0], r2[1], 4);
    for (const t of t2.v) {
      const y = Y(t, 2);
      if (y < pad.t - 1 || y > h - pad.b + 1) continue;
      g.fillText(fmt(t, t2.step), w - pad.r + 6, y + 3);
    }
  }

  // 기준선 -- 숫자만으로는 좋은지 나쁜지 모르는 값에 눈금을 준다.
  // 축이 둘인 칸에서는 기준선 둘이 거의 같은 높이에 올 수 있다 (`target_kl` 과
  // `ent_target`).  글자가 포개지면 **둘 다** 못 읽으므로 한 줄씩 내려 적는다.
  const taken = [];
  for (const r of refs) {
    const y = Y(r.y, r.ax);
    if (y < pad.t || y > h - pad.b) continue;
    g.strokeStyle = r.c; g.lineWidth = 1; g.setLineDash([3, 3]);
    g.beginPath(); g.moveTo(pad.l, y); g.lineTo(w - pad.r, y); g.stroke();
    g.setLineDash([]);
    g.fillStyle = r.c; g.textAlign = "left"; g.font = "9px system-ui, sans-serif";
    let ly = y - 3;
    while (taken.some(v => Math.abs(v - ly) < 10)) ly += 10;
    taken.push(ly);
    g.fillText(r.l, pad.l + 4, ly);
    g.font = "10px system-ui, sans-serif";
  }

  for (const s of series) {
    if (!s.pts.length) continue;
    g.strokeStyle = s.c; g.lineWidth = s.faint ? 1 : (s.l.includes("(EMA") ? 2.2 : 1.5);
    g.globalAlpha = s.faint ? 0.22 : 1;             // 이동평균 밑에 까는 판별 값
    g.lineJoin = "round";
    g.setLineDash(s.dash || []);
    g.beginPath();
    s.pts.forEach((p, i) => {
      const x = X(p[0]), y = Y(p[1], s.ax || 1);
      i ? g.lineTo(x, y) : g.moveTo(x, y);
    });
    g.stroke();
    g.globalAlpha = 1;
    // 점이 하나뿐이면 선이 안 보인다 -- 점으로 찍는다
    if (s.pts.length === 1) {
      g.fillStyle = s.c;
      g.beginPath();
      g.arc(X(s.pts[0][0]), Y(s.pts[0][1], s.ax || 1), 2.5, 0, 7);
      g.fill();
    }
  }
  g.setLineDash([]);

  // 시점 커서.  곡선은 전체를 그대로 두고 그 위에 세로선만 얹는다
  for (const u of cursor || []) {
    const x = Math.round(X(u.x)) + .5;
    if (x < pad.l || x > w - pad.r) continue;
    g.strokeStyle = u.c; g.lineWidth = 1; g.globalAlpha = .85;
    g.setLineDash([2, 3]);
    g.beginPath(); g.moveTo(x, pad.t); g.lineTo(x, h - pad.b); g.stroke();
    g.setLineDash([]); g.globalAlpha = 1;
    // 각 계열이 이 선과 만나는 지점을 점으로
    for (const s of series) {
      const p = valueAt(s.pts, u.x);
      if (!p || Math.abs(X(p[0]) - x) > 6) continue;
      g.fillStyle = s.c;
      g.beginPath(); g.arc(X(p[0]), Y(p[1], s.ax || 1), 2.5, 0, 7); g.fill();
    }
  }
}

/** 눈금값.  소수 자리는 눈금 간격이 정한다 (step 0.005 -> 세 자리). */
function fmt(v, step) {
  if (!isFinite(v)) return "-";
  if (Math.abs(v) >= 1e6) return (v / 1e6).toFixed(2) + "M";
  const dp = step ? Math.max(0, Math.min(6, -Math.floor(Math.log10(step)))) : 2;
  if (Math.abs(v) >= 1000) return Math.round(v).toLocaleString();
  return v.toFixed(dp);
}

/** x 축 -- 12,800 스텝은 "12.8k" 가 읽기 쉽다.  다만 눈금 간격이 1,000 보다
 *  촘촘하면 k 로 줄이는 순간 세 눈금이 전부 "5.9k" 가 되어 버린다.  이터 축은
 *  값이 작아 간격이 1 아래로 내려갈 수 있으므로 그때는 소수로 찍는다. */
const fmtStep = (v, step) =>
  Math.abs(v) >= 1e6 && step >= 1e4 ? (v / 1e6).toFixed(v % 1e6 ? 2 : 0) + "M"
  : Math.abs(v) >= 1000 && step >= 1000 ? (v / 1000).toFixed(v % 1000 ? 1 : 0) + "k"
  : step && step < 1 ? fmt(v, step)
  : Math.round(v).toLocaleString();

// ---------------------------------------------------------------- 상대풀 전적

/** 상대별로 최근 N 에피소드를 잘라 집계한다.  기준 실행 하나만 본다 -- 여러
 *  실행의 에피소드를 한 표에 섞으면 무엇의 승률인지 알 수 없다. */
/** 상대별 **모집단** 전적을 한 모양으로 맞춰 돌려준다.
 *
 *  우선순위:
 *    1. `pool_w.json` 의 `rec` -- 리그 담당이 싣는 중인 칸.  생기면 이것을 쓴다.
 *       `{태그: {n, win, loss, draw}}` 와 `{태그: [점수합, 판수]}` 둘 다 읽는다.
 *    2. `progress.json` 의 `league/<태그>` -- 지금 있는 것.  점수합과 판수만
 *       나오므로 승/패/무는 갈라지지 않는다 (점수 = 승 1 · 무 0.5 · 패 0).
 *  둘 다 없으면 `null` -- 그때만 표가 잘린 판 기록으로 물러선다. */
function popRec(d) {
  const fromRec = () => {
    const raw = d.rec;
    if (!(raw && typeof raw === "object" && Object.keys(raw).length)) return null;
    const out = {};
    for (const [k, v] of Object.entries(raw)) {
      if (Array.isArray(v) && v.length >= 2) out[k] = {n: +v[1], score: +v[0]};
      else if (v && typeof v === "object" && isFinite(+v.n)) {
        out[k] = {n: +v.n, win: +v.win, loss: +v.loss, draw: +v.draw,
                  score: isFinite(+v.win) ? +v.win + 0.5 * (+v.draw || 0) : undefined};
      }
    }
    return Object.keys(out).length ? out : null;
  };
  const fromLeague = () => {
    const lg = leagueRec(d.ups || []);
    if (!Object.keys(lg).length) return null;
    const out = {};
    for (const [k, t] of Object.entries(lg)) out[k] = {n: t[1], score: t[0]};
    return out;
  };
  // 🔴 **커서를 끌었으면 `rec` 을 쓰면 안 된다.**  `pool_w.json` 은 지금 값 **한
  // 벌**이라 과거 이력이 없다.  커서를 iteration 1,000 으로 끌어도 판 수와
  // 승/패/무가 최신 누적에 머물러, 표 머리줄은 "iteration 1,000" 인데 칸은
  // 4,600 것이었다 (실측: ace 가 460,521 판 그대로였고, iteration 4,129 에야
  // 붙은 착취자 줄까지 전적을 달고 떠 있었다).  한 줄 안에서 두 시점이 섞이는
  // 바로 그 무늬다.
  //
  // `progress.json` 의 `league/<태그>` 는 **이터마다의 증분** `[점수합, 판수]` 라
  // 커서까지만 더하면 그 시점의 누적이 그대로 나온다 -- 눈금도 같다
  // (점수 = 승 1 · 무 0.5 · 패 0).  `d` 는 이미 `sliceTo` 로 잘린 것이다.
  const past = S.cursor !== null;
  if (past) {
    const lg = fromLeague();
    if (lg) return {src: "progress.json league/*", by: lg, cut: true};
    // 진행 기록에 `league/*` 이 없는 실행(CPU 경로)뿐이다.  그때는 최신 값을
    // 쓰되 **커서를 안 따라간다고 적는다** -- 조용히 쓰는 것이 제일 나쁘다.
    const rc = fromRec();
    if (rc) return {src: "pool_w.json rec", by: rc, stale: true};
    return null;
  }
  const rc = fromRec();
  if (rc) return {src: "pool_w.json rec", by: rc};
  const lg = fromLeague();
  if (lg) return {src: "progress.json league/*", by: lg};
  return null;
}

/** **최근 창에서 실제로 붙은 판의 비중.**
 *
 *  🔴 전에는 `pool_w.json` 의 `rec`(= 실행 전체 누적)으로 냈다.  거기에는 **은퇴한
 *  구성원 50 명의 판이 다 들어 있어서**, 지금 좌석을 받은 7 명이 전부 1 % 근처로
 *  눌리고 합이 100 에 한참 못 미쳤다.  목표는 "지금 좌석 배분"(합 100 %)인데
 *  실제는 "실행 전체 누적"이라 **애초에 비교 대상이 아니었고**, 그것을 한 줄에
 *  `목표 / 실제` 로 나란히 찍으니 읽는 사람은 같은 눈금이라고 믿었다.
 *  실측(g0probe it 3181): self@3087 목표 31.2 / 실제 0.3 %, ace 목표 12.5 / 실제 0.2 %.
 *
 *  `progress.json` 의 `league/<태그>` 는 **이터마다의 증분** `[점수합, 판수]` 라
 *  (`gpu/league.League.drain` -> `train_gpu` 의 `logger.record`), 최근 몇 이터만
 *  더하면 그 구간의 실제 대전 분포가 그대로 나온다.  분모는 같은 구간의 전체
 *  판이므로 **합이 100 %** 이고 목표와 눈금이 같아진다.
 *
 *  창은 **좌석 재배치 주기**(`league.snap_every`, 기본 63 이터)다.  더 넓게 잡으면
 *  옛 좌석 배분의 판이 섞이고, 더 좁게 잡으면 판 하나(42 이터)가 안 끝나 빈다.
 *  `gpu/league.RETIRE_WINDOW`(20,000 판)는 **못 쓴다** -- 그것은 구성원마다 따로
 *  세는 창이라 다들 20,000 에서 포화해 비중이 전부 똑같아진다.
 */
function metWindow(d) {
  const win = Math.max(1, +((d.league || {}).snap_every) || 60);
  const rows = (d.ups || []).slice(-win);
  const by = {};
  let total = 0;
  for (const r of rows) {
    for (const k in r) {
      if (!k.startsWith("league/")) continue;
      const v = r[k];
      if (!Array.isArray(v) || v.length < 2) continue;
      const n = +v[1] || 0;
      by[k.slice(7)] = (by[k.slice(7)] || 0) + n;
      total += n;
    }
  }
  return {by, total, win, iters: rows.length};
}

/** 착취자 실행의 상대 표 -- **줄이 하나**다.
 *
 *  🔴 착취자의 상대는 **얼린 Main 하나 고정**이다 (좌석 배분을 안 탄다).  그래서
 *  이 표를 비워 두면 안 된다 -- 줄이 하나인 것이 맞는 모양이고, 그 한 줄이
 *  **"Main 에 약점이 있나" 의 답**이다.
 *
 *  칸은 Main 과 같이 **판 기록의 최근 N 판**(`epStats`)이다 -- 착취자 자기 기록
 *  `exp_<성향>/episodes_<성향>.jsonl` (서버 `/api/episodes`). */
/** 판 기록 몇 줄 -> 표 한 줄의 노랑 칸.  Main 과 착취자가 **같은 계산**을 쓴다. */
function epStats(rs) {
  const n = rs.length;
  const win = rs.filter(r => r.won).length;
  const loss = rs.filter(r => r.outcome === "died").length;
  const avg = f => n ? rs.reduce((a, r) => a + (f(r) || 0), 0) / n : 0;
  const kills = rs.filter(r => r.won);
  return {
    n, win, loss, draw: n - win - loss,
    rate: n ? win / n : 0,
    tkill: kills.length ? kills.reduce((a, r) => a + r.t, 0) / kills.length : null,
    wez: avg(r => r.wez_time),
    track: avg(r => r.longest_track),
    trend: rs.map(r => (r.won ? 1 : 0)),
  };
}

function expRecordRows() {
  const e = (cur().exp || {})[expOf(S.run).exploiter] || null;
  const rows = [];
  if (e && isFinite(+e.n)) {
    const n = +e.n;
    rows.push({
      // 상대 이름은 **몇 이터의 Main 인가**로 적는다 -- 착취자는 500 이터마다
      // Main 가중치로 되돌려지므로 "어느 시점의 Main 이냐" 가 곧 이 숫자의 뜻이다.
      // 서버가 이 번호를 **화면 이터 축으로 옮겨** 보낸다 (`main_it_raw` 가 날것).
      key: e.main_it ? `main@${e.main_it}` : "Main(얼림)",
      itRaw: e.main_it_raw ?? null,
      pop: {n, win: +e.win, loss: +e.loss, draw: +e.draw,
            score: (+e.win || 0) + 0.5 * (+e.draw || 0)},
      // 좌석은 전부 이 상대다 -- 목표도 실제도 100 %.  "합이 100 % 인 같은 눈금"
      // 규칙을 그대로 지킨다.
      share: 1, met: 1,
      inPool: true, fixed: true,             // 머리말 없이 한 줄만 나오게
      status: "main", retiredIt: null,
      // 🔴 리셋 주기는 **`run.json` 에서 읽는다** (`exp_reset_it`).  전에 `500` 이
      // 문장에 박혀 있었는데 그 값은 설정이고, 지금 리셋 조건을 손보는 중이다 --
      // 박아 두면 설정을 바꾼 날부터 화면이 조용히 거짓말을 한다.
      // 🔴 **주기가 아니다** (2026-09-18).  착취자는 우위(= 점수율 - 기준선)가
      // 메워지면 되돌아가고, `exp_reset_it` 은 그때까지 못 갈 때 거두는
      // **안전장치**다 (`gpu/league.exp_reset_due`).
      // 🔴 **줄 툴팁은 `e.why` 하나로 끝내지 않는다.**  전에는 `e.why ||` 라
      // 리그가 성향 설명("맞바꾸기를 받아들이고 ...")을 실어 보내는 순간 아래
      // 문장이 통째로 가려졌다 -- 그래서 **왜 오른쪽 칸이 영영 비는지**가 줄에
      // 없었다.  성향 설명을 앞에 두고 나머지를 이어 붙인다.
      why: [e.why || "",
            `얼린 Main 스냅샷` +
              (e.main_it_raw && e.main_it_raw !== e.main_it
                ? ` · 리그 날것 이터 ${e.main_it_raw}` : "") +
              (isFinite(+cur().meta.exp_reset_it)
                ? ` · 리셋: 우위가 메워지거나 exp_reset_it ` +
                  `${(+cur().meta.exp_reset_it).toLocaleString()} 이터` : ""),
           ].filter(Boolean).join("\n"),
      // 노랑 칸 -- Main 과 같은 최근 N 판 (`S.all` 이면 기록 전부).
      ...epStats(S.all ? curCut().eps : curCut().eps.slice(-S.win)),
    });
  }
  rows.popSrc = "pool_w.json exp";
  rows.met = {iters: 0, total: rows.length ? rows[0].pop.n : 0};
  return rows;
}

function recordRows() {
  // 착취자는 상대가 하나뿐이라 아래 경로(판 기록 -> 상대별 묶기)가 통째로 안 맞는다.
  if (expOf(S.run)) return expRecordRows();
  const by = new Map();
  // 풀 가중치를 비중(합 1)으로 정규화한다.  풀에서 이미 나간 상대는 없다.
  const w = cur().pool || {};
  const sum = Object.values(w).reduce((a, v) => a + v, 0);
  const shares = {};
  for (const [k, v] of Object.entries(w)) shares[k] = sum ? v / sum : 0;
  for (const r of curCut().eps) {              // 커서 시점까지의 에피소드만
    const k = r.opp_key || r.opponent || "?";
    if (!by.has(k)) by.set(k, []);
    by.get(k).push(r);
  }
  // 실제로 만난 비중은 **같은 구간의 전체 판**에서 센다.  상대별로 최근 N 판을 자른 뒤
  // 그 개수로 비율을 내면, 모두 N 판씩 차서 상대 수로 균등해진다 (전부 10 % 처럼 보였다).
  const eps = curCut().eps;
  const tail = S.all ? eps : eps.slice(-S.win * by.size || -eps.length);
  const met = new Map();
  for (const r of tail) {
    const k = r.opp_key || r.opponent || "?";
    met.set(k, (met.get(k) || 0) + 1);
  }
  const metTotal = tail.length;
  // 🔴 모집단 전적.  있으면 판 수 · 점수 · "실제로 만난 비중" 을 여기서 낸다.
  // 판 기록으로 낸 승률은 **500 배까지 틀린다** (self@200 이 표본 62 % / 모집단 0 %).
  // **커서 시점까지로 자른 것**을 넘긴다.  안 그러면 커서를 과거로 끌어도
  // 모집단 칸만 최신 값에 머물러, 한 줄 안에서 두 시점이 섞인다.
  const pr = popRec(curCut());
  const pop = pr ? pr.by : {};
  // 🔴 "실제로 만난 비중" 의 분모는 **최근 창**이다 (`metWindow` 의 주석).
  // 누적(`pop`)으로 내면 은퇴한 구성원 50 명이 분모에 들어와 목표와 눈금이 갈린다.
  const mw = metWindow(curCut());
  /** 창 안의 판수 -> 비중.  판이 하나도 없으면 `null` (= "0 %" 가 아니라 "아직 없음"). */
  const metOf = (key) => {
    if (!mw.total) return null;
    const n = mw.by[key];
    if (n === undefined && String(key).startsWith("rival_")) return rivalMet(key);
    return n ? n / mw.total : (n === 0 ? 0 : null);
  };
  // 12-02 사용자 "맨 아래 상대 비중 제대로 표시되나": 학습 진행 기록은 11-29 부터 라이벌을 `rival_all` 한 칸으로만 적는다 --
  // 라이벌마다의 실제 비중 = (진행 기록의 라이벌 전체 몫) x (판 기록에서 그 라이벌이 차지한 몫)
  let _rivEps = 0;
  for (const [k, v] of met) if (String(k).startsWith("rival_")) _rivEps += v;
  function rivalMet(key) {
    const all = mw.by["rival_all"];
    if (!all || !_rivEps) return null;
    return (all / mw.total) * ((met.get(key) || 0) / _rivEps);
  }
  const out = [...by.entries()].map(([key, hist]) => {
    const rs = S.all ? hist : hist.slice(-S.win);     // 상대별 최근 N 에피소드
    return {
      key, ...epStats(rs),
      // 지금 풀에 있는 상대인가.  졸업(승률 80 % 를 넘겨 내보낸 것)했거나 은퇴한 상대도
      // 전적은 남으므로, 표에서 아래로 내려 구분한다.
      inPool: Object.prototype.hasOwnProperty.call(shares, key),
      // 고정 상대(스크립트 봇).  졸업·스냅샷 대상이 아니고 비중만 Elo 로 정해진다
      fixed: (cur().fixed || []).includes(key),
      share: shares[key] ?? null,            // 풀에서 이 상대를 뽑을 비중
      // 실제로 만난 비중.  **최근 창**의 진행 기록으로 낸다 -- 목표와 같은 눈금이
      // 되도록.  진행 기록이 없는 옛 실행만 판 기록 표본으로 물러선다.
      met: mw.total ? metOf(key) : (met.get(key) || 0) / (metTotal || 1),
      pop: pop[key] || null,
    };
  });

  // 졸업한 상대는 **졸업 당시로 얼려** 남긴다 (서버가 그 상대의 마지막 40 판으로 낸 값).
  // 판 기록 창(MAX_ROWS)에서 빠져도 사라지지 않고, 창이 줄어도 값이 움직이지 않는다 --
  // 얼리기 전에는 졸업 직전 이기던 판만 남아 승률이 계속 올라가 보였다.
  const rows = out.filter(r => Object.prototype.hasOwnProperty.call(shares, r.key));
  for (const c of cur().career || []) {
    if (Object.prototype.hasOwnProperty.call(shares, c.key)) continue;   // 지금 풀은 위에서 그렸다
    rows.push({
      key: c.key, n: c.n, total: c.total, win: c.win, loss: c.loss, draw: c.draw,
      inPool: false, fixed: false, share: null, frozen: true,
      met: metOf(c.key),
      rate: c.n ? c.win / c.n : 0, tkill: c.tkill,
      wez: c.wez, track: c.track, trend: c.trend || [],
      pop: pop[c.key] || null,
    });
  }

  // 🔴 **판 기록에 한 줄도 없는 상대는 표에서 통째로 빠져 있었다.**  실측:
  // `self@400` 이 좌석 48 중 41 (85 %) 을 받고 있는데 표에 없었다 -- 지금 제일
  // 많이 붙는 상대가 화면에 아예 안 보였다는 뜻이다.  풀이나 모집단 전적에
  // 있으면 판 기록이 없어도 줄을 만든다.
  const seen = new Set(rows.map(r => r.key));
  for (const key of [...Object.keys(shares), ...Object.keys(pop)]) {
    if (seen.has(key)) continue;
    seen.add(key);
    rows.push({
      key, n: 0, win: 0, loss: 0, draw: 0,
      inPool: Object.prototype.hasOwnProperty.call(shares, key),
      fixed: (cur().fixed || []).includes(key),
      share: shares[key] ?? null,
      met: metOf(key),
      pop: pop[key] || null,
      rate: 0, tkill: null, wez: 0, track: 0, trend: [],
    });
  }
  // 🔴 **왜 좌석이 없는지**를 줄마다 붙인다 (`pool_w.json` 의 `league.status`
  // ·`league.why`).  없으면 은퇴한 상대가 "좌석 0" 으로만 보이고, 배울 것이
  // 없어서 뺀 것인지 아직 안 재 본 것인지가 화면 어디에도 안 적힌다.
  // 옛 실행에는 이 칸이 없다 -- 그때는 전부 `null` 이라 열이 `-` 로만 찍힌다.
  const lgx = cur().league || {};
  const stat = lgx.status || {};
  const whys = lgx.why || {};
  const rit = lgx.retired_it || {};
  for (const r of rows) {
    r.status = stat[r.key] || null;
    r.why = whys[r.key] || null;
    r.retiredIt = rit[r.key] ?? null;      // 은퇴한 iteration (없으면 null)
  }
  // 🔴 11-29 사용자: "상대 1800 개 다 넣지 말고 전체 모델 (개수) 이랑 셀프플레이랑 나머지만" -- 라이벌을 한 줄로 합친다.
  // 개개인 승률은 학습 쪽에서 따로 본다.  판 수 · 승 · 패 · 무 · 비중 · 모집단 전적을 더한다.
  {
    const isR = r => String(r.key).startsWith("rival_");
    const rv = rows.filter(r => isR(r) && r.inPool);        // 지금 앉은 것만 (뺀 사본 · 은퇴 라이벌은 뺀다)
    if (rv.length > 1) {
      const sum = f => rv.reduce((x, r) => x + (+f(r) || 0), 0);
      const n = sum(r => r.n), win = sum(r => r.win), loss = sum(r => r.loss), draw = sum(r => r.draw);
      const pn = sum(r => r.pop && r.pop.n), pw = sum(r => r.pop && r.pop.win),
            pl = sum(r => r.pop && r.pop.loss), pd = sum(r => r.pop && r.pop.draw),
            ps = sum(r => r.pop && r.pop.score);
      const agg = {
        key: `전체 모델 (${rv.length.toLocaleString()} 개)`, n, win, loss, draw,
        rate: n ? win / n : 0, tkill: null, wez: 0, track: 0, trend: [],
        inPool: rv.some(r => r.inPool), fixed: true,
        share: rv.some(r => r.share != null) ? sum(r => r.share) : null,
        met: rv.some(r => r.met != null) ? sum(r => r.met) : null,
        pop: pn ? {n: pn, win: pw, loss: pl, draw: pd, score: ps} : null,
        status: "fixed", why: null, retiredIt: null,
      };
      // 12-02: 앉은 라이벌이 적으면 (학습 풀 13 개 등) 하나씩 남긴다 -- 합칠 때 (11-29) 는 1,800 개였다
      const keep = rv.length <= 40 ? rows.filter(r => !isR(r) || r.inPool) : rows.filter(r => !isR(r));
      if (rv.length <= 40) agg.key = `학습 풀 합계 (${rv.length} 개)`;
      rows.length = 0;
      rows.push(agg, ...keep);
    }
  }
  rows.popSrc = pr ? pr.src : null;
  // 커서를 끌었는데도 모집단이 최신 한 벌뿐인가 (`popRec` 의 `stale`).
  rows.popStale = !!(pr && pr.stale);
  rows.met = mw;                         // 실제 비중을 낸 창 (머리글에 적는다)
  return rows;
}

/** 상대 그룹 이름.  좌석을 나누는 단위이고 `league.json`·`pool_w.json` 에 이
 *  낱말로 남으므로 **기록과 같은 이름**을 화면에 낸다 (`gpu/league.GROUPS`). */
const POOL_GROUP = {latest: "latest", recent: "recent", nash: "nash",
                    cand: "cand", fixed: "fixed", bots: "bots",
                    // 앉을 상대가 없는 그룹의 몫을 모아 **보관 전체**에 PFSP 로
                    // 다시 나눈 좌석.  몫 표의 어느 그룹도 아니다.
                    spread: "spread",
                    // 2026-09-18 개편.  현역 7 = ace(fixed) 1 + 자가대전 6.
                    // `active` 는 선발·은퇴가 도는 다섯 자리, `pfsp` 는 그 다섯 +
                    // latest 가 나눠 갖는 좌석 덩어리 (몫 표 쪽 이름).
                    active: "active", pfsp: "pfsp",
                    // 2026-09-18 착취자.  두 가지가 있고 **뜻이 다르다**:
                    //   exploit    착취자의 얼린 사본이 **Main 의 상대로** 앉은 좌석
                    //   exp:<성향> 착취자가 **자기가 배우는** 좌석 (상대는 얼린 Main)
                    // 위는 Main 의 상대 명부에 들어가고 아래는 안 들어간다.
                    exploit: "exploit(상대)", exp: "exp(학습)",
                    // 2026-09-26 고정 정책 상대 (v2 1,701억).  ace 처럼 좌석이 박혀 있고
                    // 은퇴하지 않는다 -- 풀 그룹은 `fixed`, 좌석 그룹 이름만 `anchor`.
                    anchor: "anchor(v2 고정)",
                    // 2026-09-29 고정 정책 v1 (1,508억, 관측 v1 을 리그가 좌석 구간만 따로 만든다)
                    anchor_v1: "anchor(v1 고정)",
                    // 2026-09-29 영구 사다리 -- 옛 Main 사본, 은퇴 · 정리 없이 이 몫을 돌아가며 받는다
                    perm: "perm(사다리)",
                    retired: "은퇴", archive: "보관"};
/** 좌석이 없는 상대의 상태.  **왜 없는지**가 표에 적혀야 한다 (`league.status`).
 *  값은 `pool_w.json` 의 키 그대로다 -- 옮겨 적을 것이 없어야 기록과 대조된다. */
const POOL_STATUS = {latest: "최신", active: "현역", fixed: "고정",
                     exploit: "착취자 본체", retired: "은퇴", archive: "보관",   // 12-02: 지금 착취자 (학습 · 쉬는 중) 의 Main 쪽 좌석 -- @숫자 붙은 과거 사본과 구분
                     // 영구 사다리 (gpu/league.py 1c 절): 이번 재배치에 좌석을 받았다 / 차례를 기다린다
                     perm: "perm(사다리)", perm_wait: "perm(대기)",
                     // 착취자 화면 전용 -- 착취자의 상대는 얼린 Main 하나뿐이다
                     main: "Main(얼림)"};
/** 구성원 종류.  `pool_w.json` 의 `kinds` 키 그대로다. */
const POOL_KIND = {self: "자가대전", exploiter: "착취자", bot: "봇",
                   // 착취자가 약점을 확정한 시점의 사본.  풀에 **영구 등록**된
                   // 보통 구성원이라 좌석·은퇴가 자가대전 스냅샷과 같다
                   // (gpu/league.py EXP_SNAP_KIND).
                   exp_snap: "exp_snap(보존)",
                   // 얼린 외부 정책 고정 상대 (gpu/league.py ANCHOR_KIND)
                   anchor: "anchor(고정 정책)"};
const nameOf = (tbl, k) => tbl[k] || k;
const countLine = (tbl, o) => Object.entries(o || {})
  .map(([k, v]) => `${nameOf(tbl, k)} ${v}`).join(" · ");

/** 상대 표 위의 한 줄 -- **왜 목표 비중이 저 값인지**를 적는다.
 *
 *  좌석 배정은 몫 표(`SEAT_SHARE`)와 다를 수 있다.  빈 그룹(아직 스냅샷이
 *  없거나 후보가 없는 그룹)의 좌석은 최신 스냅샷이 받기 때문이다
 *  (`gpu/league.py seat_plan`).  그 사정을 안 적으면 "왜 목표가 저러냐" 를
 *  표만 보고는 알 수 없다. */
function drawPoolNote() {
  const el = $("pool-note");
  if (!el) return;
  const lg = cur().league;
  const elo = cur().elo;
  // 착취자는 좌석 배분을 안 탄다 -- 얼린 Main 하고만 붙는다.  Main 의 좌석 표를
  // 여기 그리면 "이 착취자가 저 상대들과 붙는다" 로 읽힌다.
  const ex = expOf(S.run);
  if (ex) {
    setText(el, `${ex.main} 의 착취자 ${ex.exploiter} · 상대는 얼린 Main · ` +
      `좌석 ${(lg || {}).exp_seats_each ?? "-"} · PFSP 없음`);
    el.title = "gpu/league.py EXPLOITER_OPP_SEATS_EACH — 착취자는 리그 좌석 배분을 " +
      "안 타서 상대별 표가 없다.";
    drawPoolEvents(null);          // 착취자 화면에 Main 의 재배치 사건이 남으면 안 된다
    return;
  }
  const eloBit = (elo === null || elo === undefined)
    ? "" : `Main Elo ${Math.round(elo).toLocaleString()}`;
  if (!lg) {
    // CPU 셀프플레이는 좌석이 없다.  파일 자체가 없는 실행은 **그렇다고 적는다** --
    // 빈 줄로 두면 "share 칸이 왜 전부 `-` 냐" 를 화면만 보고는 알 수 없다.
    const none = !Object.keys(cur().pool || {}).length && eloBit === "";
    setText(el, none ? "pool_w.json 없음 — 목표 비중 없음" : eloBit);
    el.title = none
      ? "리그가 pool_w.json 을 쓰기 전에 실행이 끝났거나, 상대풀을 안 쓰는 실행."
      : "";
    drawPoolEvents(null);
    return;
  }
  // 빈 그룹은 몫만 있고 앉을 상대가 없다 -- 그 좌석은 최신 스냅샷이 받는다.
  // 표시에 별표를 달지 않으면 "내시 핵심 20 좌석" 을 곧이곧대로 읽게 된다.
  //
  // 🔴 **그룹별 좌석 내역은 툴팁으로 갔다** (2026-09-18).  줄마다의 좌석 수는
  // 아래 표의 `share target` 열이 이미 보여주므로 여기서 또 세는 것은 중복이고,
  // 열두 가지를 가운뎃점으로 이어 붙인 덩어리가 읽히지 않았다.
  const empty = new Set(lg.empty || []);
  const seats = Object.entries(lg.groups || {})
    .map(([k, v]) => `${nameOf(POOL_GROUP, k)} ${v}${empty.has(k) ? "*" : ""}`)
    .join(" · ");
  // 🔴 **좌석이 두 종류다.**  전체 좌석(48) 중 Main 이 상대를 만나는 좌석은
  // 33 뿐이고 나머지 15 는 착취자가 **자기 학습에** 쓴다.  아래 표의 `share` 는
  // Main 좌석 기준인데 이 줄에 `seats 48` 만 뜨면 읽는 사람이 48 로 나눈다
  // (`ace 12.1 %` 를 12 % 로 읽지만 전체로는 8.3 % 다).  둘 다 적는다.
  // 🔴 **남기는 것은 분모뿐이다** (2026-09-18).
  //   seats    아래 `share target` 열이 이 수로 나눈 값이다 -- 분모.
  //   members  구성원 총수.  표는 페이지로 잘려 있어 화면에서 셀 수 없다.
  //   Elo      다른 데 없는 수.
  // 뺀 것과 간 곳:
  //   그룹별 좌석 내역 -> 툴팁 (줄마다의 좌석은 `share target` 열에 이미 있다)
  //   roster 현역/은퇴/보관 -> 페이저가 이미 센다 (두 군데서 세면 언젠가 갈라진다)
  //   snapshot @n 축 설명 -> `self@n` 이름이 실제로 쓰이는 표 안 머리줄로
  //   reseat 사건 -> 별도 줄 (`#pool-events`)
  const ms = +lg.main_seats;
  const bits = [isFinite(ms) && ms > 0
    ? `좌석 ${lg.seats} (Main ${ms}` +
      (lg.seats > ms ? ` + 착취자 ${lg.seats - ms}` : "") + ")"
    : `좌석 ${lg.seats}`];
  if (lg.members) bits.push(`구성원 ${lg.members}`);
  if (eloBit) bits.push(eloBit);
  setText(el, bits.join(" · "));
  const rt = lg.retire || {};
  // 툴팁은 **설정값 표**다.  문장이 아니라 파라미터와 그 값을 적는다.
  el.title =
    `그룹별 좌석: ${seats}${empty.size ? "   (* 몫은 있으나 구성원 없음)" : ""}\n` +
    `종류별 구성원: ${countLine(POOL_KIND, lg.kinds)}\n` +
    `좌석 몫: ${countLine(POOL_GROUP, lg.share)}\n` +
    `PFSP ${lg.pfsp} · p = 창 안에서 잰 점수율 (Elo 아님)\n` +
    `ace(fixed)${(lg.share || {}).anchor ? " · v2(anchor)" : ""}` +
    `${(lg.share || {}).anchor_v1 ? " · v1(anchor_v1)" : ""}: 고정 몫\n` +
    (lg.perm ? `perm 사다리: ${lg.perm.every} 이터마다 · 구성원 ${lg.perm.n}/${lg.perm.max} · ` +
      `좌석 ${lg.perm.seats} 개를 PFSP 무게 x 안 만난 이터 수로 돌림` +
      `${lg.perm.full_it >= 0 ? ` · 이터 ${lg.perm.full_it} 부터 가득` : ""}\n` : "") +
    (rt.at ? `은퇴: 점수율 95% 하한 > ${rt.at} · ` +
      `창 ${(rt.window || 0).toLocaleString()} 판 · ` +
      `최소 n ${(rt.min_n || 0).toLocaleString()} · ` +
      `${(rt.ttl_it || 0).toLocaleString()} 이터 뒤 복귀\n` : "") +
    "목표 비중 = 좌석 / Main 좌석 · 실제 = 창 안 판 / 전체";
  drawPoolEvents(lg);
}

/** 🔴 **이번 재배치에서 일어난 일.**  머리글이 아니라 **사건**이다 -- 매 이터
 *  바뀌는 것을 고정 설명 줄에 섞으면 무엇이 상태이고 무엇이 방금 일어난 일인지
 *  구분이 없어진다.  없으면 줄 자체가 사라진다. */
function drawPoolEvents(lg) {
  const el = $("pool-events");
  if (!el) return;
  const ev = (lg || {}).events || {};
  const bits = [
    (ev.retired || []).length ? `<b>은퇴</b> ${ev.retired.join(", ")}` : "",
    (ev.recalled || []).length ? `<b>복귀</b> ${ev.recalled.join(", ")}` : "",
    (ev.forgot || []).length
      ? `<b class="bad">망각</b> ${ev.forgot.join(", ")}` : ""].filter(Boolean);
  el.hidden = !bits.length;
  if (!bits.length) return;
  const html = `<span class="tag">재배치</span>${bits.join(" · ")}`;
  if (el.dataset.sig !== html) { el.dataset.sig = html; el.innerHTML = html; }
}

/** 표 위의 경고 한 줄 -- **어느 칸이 모집단이고 어느 칸이 표본인지.**
 *
 *  🔴 이 표가 조용히 거짓말을 하던 자리다.  `episodes_*.jsonl` 은 이터당
 *  `--ep-per-iter` 줄로 잘리는데 판이 동기화돼 있어 시간초과는 한 이터에 몰려
 *  오고 격추는 흩어져 온다 -- 몰려 온 쪽만 잘려 짧은 판이 과대표집된다.
 *  실측(g0probe): 이 표가 `self@200` 을 62 % 승률로 그리고 있었는데
 *  모집단(`league/self@200`, 55,924 판)은 점수율 0.500, 즉 전부 무승부였다. */
function drawSrcNote(rows) {
  const el = $("record-src");
  if (!el) return;
  // 🔴 **이 수는 "칸을 채운 표본" 이어야 한다.**  서버 상한에 닿으면 파일 줄
  // 수(`games`)와 화면에 온 줄 수가 갈리는데, 그때 파일 줄 수를 적으면 아래
  // 칸이 안 본 판까지 세어 놓은 셈이 된다 (실측 파일 17,364 / 화면 5,000).
  const d0 = cur();
  const smp = d0.epsCut ? (d0.epsCap || 0)
    : ((S.runs.find(r => r.name === S.run) || {}).games || 0);
  const met = rows.met || {iters: 0, total: 0};
  const lg = cur().league || {};
  // 열 머리.  **창과 분모를 여기 적는다** (아래 두 갈래가 같은 칸을 쓴다).
  const ths = document.getElementById("th-share");
  // 착취자는 상대가 **얼린 Main 하나**라 줄이 하나다.  그 한 줄이 이 기능의 답이라
  // 🔴 **기준선을 반드시 같이 적는다** -- 기준선 없이 "31 %" 만 보면 "지고 있네" 로
  // 읽힌다.  실제로 그 자리에서는 Main 자신도 50 % 를 못 낸다 (ABEAM 좌석 비대칭 +
  // `swap_p` 0.7 로 학습자 좌석이 70 % 확률로 325 kt 불리한 쪽을 받는다).
  const thEps = document.getElementById("th-eps");
  const ex = expOf(S.run);
  if (ex) {
    const one = rows[0] || null;
    if (ths) setText(ths, "목표/실제 비중 (착취자 좌석)");
    // 🔴 **분모는 그 열의 머리글로.**  전에는 산문 배너 한가운데 있어서 읽는
    // 사람이 어느 분모가 어느 열 것인지 짝지어야 했다.
    // 착취자 실행은 목록(`/api/runs`)에 판수가 없다 -- 받은 판 기록 줄 수를 쓴다.
    if (thEps) setText(thEps, `판 (${d0.epsCut ? "최근 " : ""}n=${num0(
      d0.epsCut ? smp : d0.eps.length)})`);
    // 맥락(상대가 누구고 어떻게 고르나)은 **툴팁 한 곳**에 모은다.
    const html = `판 기록: <code>exp_${ex.exploiter}/episodes_${ex.exploiter}.jsonl</code> — ` +
      `착취자 자기 기록, Main 에 안 섞임`;
    el.hidden = false;
    if (el.dataset.sig !== html) { el.dataset.sig = html; el.innerHTML = html; }
    return;
  }
  // 열 머리에도 창을 적는다 -- 창을 안 적은 비율은 이 저장소에서 이미 여러 번
  // 사람을 헛짚게 했다.
  //
  // 🔴 **분모도 같이 적는다.**  안내줄에는 `seats 48` 이 뜨는데 이 열의 비중은
  // **Main 좌석 33 기준**이다 (나머지 15 는 착취자가 자기 학습에 쓰는 좌석이라
  // "Main 이 누구와 붙나" 에는 안 들어간다).  분모를 안 적으면 `ace 12.1 %` 를
  // "48 좌석 중 12 %" 로 읽게 된다 -- 실제로는 33 중 12 %, 전체로는 8.3 % 다.
  // 이 저장소는 분모·창·판수를 안 적은 숫자로 이미 여러 번 헛짚었다.
  const den = isFinite(+lg.main_seats) ? `Main 좌석 ${lg.main_seats}` : "";
  if (ths) setText(ths, "목표/실제 비중" +
    (den || met.iters
      ? ` (${[den, met.iters ? `최근 ${met.iters} 이터` : "",
              met.total ? `n=${num0(met.total)}` : ""]
          .filter(Boolean).join(" · ")})` : ""));
  // 🔴 **분모는 그 열의 머리글로 간다** (2026-09-18).  전에는 표 위 배너에
  // 목록으로 있어서, 읽는 사람이 어느 분모가 어느 열 것인지 짝지어야 했다.
  if (thEps) {
    setText(thEps, `판 (${d0.epsCut ? "최근 " : ""}n=${num0(smp)})`);
  }
  // 모집단이 승/패/무까지 주면 그 칸은 비율 셋이 되고, 점수합만 주면 한 수가 된다.
  // **머리줄이 그것을 따라가야** 0.502 와 "0% / 0% / 100%" 가 같은 이름 밑에
  // 번갈아 뜨는 일이 없다.
  // 🔴 **커서를 끌었을 때 무엇이 따라가고 무엇이 안 따라가는지.**  `pool_w.json` 은
  // 지금 값 **한 벌**이라 과거 이력이 없다 -- `share` 의 **목표**, `status`, 은퇴
  // 사유는 커서를 끌어도 최신에 머문다.  `games`/`score` 는 진행 기록의 증분으로
  // 다시 세서 따라가지만 (`popRec`), 그 사정을 안 적으면 한 줄 안에서 두 시점이
  // 섞인 것을 읽는 사람이 알 길이 없다.
  const cutNote = S.cursor === null ? ""
    : `<b class="bad">⏱ @이터 ${curIter().toLocaleString()}</b> ` +
      (rows.popStale
        ? `판 수·점수 <code>pool_w.json</code> 최신 (커서 안 따름)`
        : `판 수·점수 커서까지 Σ <code>league/*</code>`) +
      ` · 목표 비중·상태·은퇴 사유: <code>pool_w.json</code> 최신 (커서 안 따름)`;
  // 🔴 **한 줄을 넘기지 않는다.**  출처·분모·창은 위에서 각 열 머리글로 갔고,
  // 여기 남는 것은 (1) 모집단이 아예 없다는 경고, (2) 서버 상한 잘림,
  // (3) 커서를 끌었을 때 무엇이 안 따라가는지 -- **셋 다 조건부**다.
  const html = [
    rows.popSrc ? "" : `<b class="bad">모집단 -</b> <code>league/*</code> 없음, ` +
      `<code>pool_w.json rec</code> 없음 — 아래 칸은 전부 ⚠ 표본`,
    // 🔴 **두 번 잘린다.**  위는 학습기가 이터당 상한으로 자른 것이고, 이것은
    // 서버가 넘기는 줄 수 상한이다.  둘째 잘림은 말없이 일어나던 자리다.
    curCut().epsCut ? `<b class="bad">✂</b> ${epsCutNote()}` : "",
    cutNote,
  ].filter(Boolean).join("&nbsp;&nbsp;");
  el.hidden = !html;
  if (el.dataset.sig !== html) { el.dataset.sig = html; el.innerHTML = html; }
}

/** 착취자 셋이 **Main 을 몇 % 로 이기는가** (2026-09-18).
 *
 *  🔴 이 표가 착취자 기능의 답이다.  숫자의 뜻은 하나다 -- **Main 에 약점이
 *  있나.**  착취자는 얼린 Main 하고만 붙고 (좌석 배분을 안 탄다) 보상 성향만
 *  다르므로, 어느 성향이 50 % 를 넘으면 그 성향이 겨누는 행동이 Main 의 구멍이다.
 *
 *  아래 표는 `pool_w.json` 의 `exp` 칸 그대로다.  그 칸은 `League.drain()` 이
 *  **내려온 판 전부**를 좌석별로 센 것이라 `episodes_*.jsonl` 처럼 잘리지 않는다.
 *
 *  `recent` 는 최근 20,000 판 창이고 `n` 은 실행 누적이다.  **둘을 같이 적는다** --
 *  누적만 보면 초반의 약한 착취자가 영원히 숫자를 눌러 앉히고, 최근만 보면
 *  사이클 초기화 직후 표본이 얇다.
 *
 *  없는 실행(착취자를 안 쓰거나 2026-09-18 이전)에서는 **통째로 숨긴다** --
 *  빈 표를 그리면 "착취자가 0 % 로 지고 있다" 로 읽힌다. */
function drawExploiters() {
  const host = $("exp-panel");
  if (!host) return;
  const exp = cur().exp;
  const lg = cur().league || {};
  const names = Object.keys(exp || {});
  if (!names.length) { host.hidden = true; host.dataset.sig = ""; return; }
  host.hidden = false;
  const pc = v => (v === null || v === undefined) ? "-"
    : `${(v * 100).toFixed(1)}%`;
  // 🔴 **없는 수를 `0` 으로 찍지 않는다.**  전에는 `Math.round(v || 0)` 라
  // 값이 없으면 `0` 이 떴다 -- 같은 줄의 비율 칸은 `pc()` 가 `-` 를 찍는데
  // 판 수만 `0` 이어서 "0 판 재 봤다" 로 읽혔다 (사이클 초기화 직후 `recent`
  // 창이 비는 자리에서 실제로 그렇게 뜬다).  잴 수 없으면 `-` 다.
  const num = v => (v === null || v === undefined || !isFinite(v))
    ? "-" : Math.round(v).toLocaleString();
  // 🔴 **기준선은 50 % 가 아니다.**  좌석 0(배우는 쪽)은 ABEAM 스폰이 대칭이
  // 아니라 (`swap_p` 0.7) 자기와 똑같은 상대에게도 50 % 를 안 낸다.  착취자도
  // 같은 좌석에 앉으므로 물어야 할 것은 "50 % 를 넘느냐" 가 아니라 "**Main
  // 자신이 그 자리에서 내는 점수보다 잘하느냐**" 다.
  //
  // 🔴 **그 값을 여기서 지어내지 않는다.**  `league.exp_baseline` 을 그대로
  // 읽는다 -- 정의가 바뀌면 (`gpu/league.exp_baseline`) 화면이 조용히 어긋난다.
  // 실제로 정의가 "latest 스냅샷 상대" 에서 "**현역 자가대전 스냅샷 전부**" 로
  // 바뀌었고 값도 0.24 대에서 0.65 대로 올라갔는데, 화면 문구만 옛 이야기(=
  // "자기 얼린 사본에게도 그만큼밖에 못 낸다")를 그대로 하고 있었다.  값이 50 %
  // 를 넘은 뒤로는 그 문장 자체가 말이 안 됐다.  그래서 **방향을 단정하는 문장을
  // 빼고** 기준선이 무엇인지(`tag`)와 판수만 적는다.
  const bl = (lg.exp_baseline && isFinite(lg.exp_baseline.rate))
    ? lg.exp_baseline : null;
  const base = bl ? bl.rate : null;
  // 🔴 **우위와 상태 칸** (2026-09-18).  `score (recent)` 만 보면 "67 % 니까
  // 이긴다" 로 읽히는데, 기준선이 67.7 % 면 그것은 **지고 있는** 수다 (실측
  // 이터 4500).  리셋 판정이 보는 값이 바로 이 우위이므로
  // (`gpu/league.exp_reset_due`) 화면과 판정이 **같은 숫자**를 봐야 한다.
  //
  // 🔴 **"아직 못 찾았다" 와 "메워졌다" 를 섞으면 안 된다.**  (옛 guard·drain 처럼) 약한 착취자는
  // 우위가 음수라 "메워졌다"(조건 A) 에 영원히 안 걸리고 시계(조건 B)로만
  // 걸린다 -- 그것이 맞는 동작이고, 상태 문구가 그 둘을 갈라 준다.
  // 문턱은 화면이 지어내지 않고 `league.exp_reset` 을 그대로 읽는다.
  const pp = v => (v === null || v === undefined || !isFinite(v)) ? "-"
    : `${v >= 0 ? "+" : ""}${(100 * v).toFixed(1)}%p`;
  const rr = lg.exp_reset || {};
  const eCls = ed => !ed ? ""
    : (ed.lo > (rr.found ?? 0.10) ? "bad"
       : (ed.hi < (rr.gone ?? 0.03) ? "ok" : "warn"));
  const eTip = e => {
    const ed = e.edge || null, lr = e.last_reset || null;
    return [
      ed ? `우위 = 최근 점수 ${pc(ed.rate)} - 기준선 ${pc(ed.base)} = ${pp(ed.edge)}` +
           ` · 95% 신뢰구간 ${pp(ed.lo)} ~ ${pp(ed.hi)} · n=${num(ed.n)}`
         : "우위 - (기준선 없음 또는 최근 창 비어 있음)",
      `찾음 = lo > ${pp(rr.found)} · 메워짐 = hi < ${pp(rr.gone)}` +
        ` · 최소 n ${num(rr.min_n)} · 유지 ${rr.hold_it ?? "-"} 이터`,
      `안전장치 리셋: 마지막 리셋 후 ${num(rr.every)} 이터`,
      // 🔴 이 번호는 **화면 이터 축**이다 (서버 `_exp_to_screen` 이 옮긴다).
      // 리그 날것은 되감긴 줄만큼 앞서 있어 그대로 두면 지금 이터보다 미래로
      // 보인다 -- 스냅샷 이름의 `@번호` 와 같은 이야기다.
      lr ? `마지막 리셋 @이터 ${num(lr.it)}` +
           (lr.it_raw && lr.it_raw !== lr.it ? ` (날것 ${num(lr.it_raw)})` : "") +
           ` · 사유=${lr.why ?? lr.label ?? "-"}` +
           (lr.peak !== null && lr.peak !== undefined
             ? ` · 최고 우위 ${pp(lr.peak)} @이터 ${num(lr.peak_it)}` : "")
         : "이 실행에 리셋 없음",
    ].join("\n");
  };
  /** 🔴 상태는 **리그가 이미 낸 필드에서 읽는다** (`edge_state` · `edge_rule` ·
   *  `league.it`) -- `exp_state_label` 이 보는 것과 같은 값이다.  화면 말만 표준
   *  용어로 바꾼다.  필드가 없는 옛 기록에서만 리그가 준 문구로 물러선다. */
  const stateOf = e => {
    const st = e.edge_state, ed = e.edge;
    if (!st || !rr.found) return e.state || "-";
    if (!ed) return "자료 없음";
    if (isFinite(+rr.min_n) && +ed.n < +rr.min_n) {
      return `재는 중 ${num(ed.n)}/${num(rr.min_n)}`;
    }
    if (!st.found) return "찾는 중";
    if (st.gone_it !== null && st.gone_it !== undefined) {
      const left = Math.max(0, (+rr.hold_it || 0) - ((+lg.it || 0) - +st.gone_it));
      return `휴식 중 · 메우는 중 ${left} 이터`;
    }
    return "휴식 중 · 약점 찾음";      // 11-26: 약점을 찾은 착취자는 갱신을 멈추고 얼린다 (train_gpu 착취자 휴식)
  };
  const body = names.map(k => {
    const e = exp[k] || {};
    const r = (e.recent || {});
    const ed = e.edge || null;
    // 🔴 **쉽게 (2026-09-21).**  누적 열(score all · kill · 판수 합)과 늘 같은 값인
    // 열(seats/envs), 내부 조절값(ent_coef)은 뺐다.  판정이 보는 것은 최근 점수와
    // 기준선의 차이 하나다 -- 그 둘과 상태만 남긴다.  숫자의 뜻은 열 머리 툴팁.
    return `<tr>
      <td class="k" title="${k} · ${(e.why || "").replace(/"/g, "&quot;")}">${globalThis.expName("exp:" + k).replace(/^착취 /, "")}</td>
      <td class="${eCls(ed) === "bad" ? "bad" : ""}"><b>${stateOf(e)}</b></td>
      <td class="n"><b>${pc(r.rate)}</b></td>
      <td class="n ${eCls(ed)}" title="${eTip(e).replace(/"/g, "&quot;")}">${ed ? pp(ed.edge) : "-"}</td>
      <td class="n dim">${num(r.n)}</td>
      <td class="n dim">${(e.H ?? null) === null ? "-" : e.H.toFixed(2)}
          / ${e.ent_target ?? lg.exp_ent_target ?? "-"}</td>
    </tr>`;
  }).join("");
  const html = `
    <div class="record-head"><h2>착취자 vs Main</h2>
      <div class="card"><div class="k">Main 기준선</div>
        <div class="v${base === null ? " none" : ""}">${
          base === null ? "-" : pc(base)}</div></div>
    </div>
    <table id="exp-table"><thead><tr>
      <th>착취자</th><th>상태</th><th>점수</th><th>Main 대비</th>
      <th>판 수</th><th>H / 목표</th>
    </tr></thead><tbody>${body}</tbody></table>`;
  if (host.dataset.sig !== html) { host.dataset.sig = html; host.innerHTML = html; }
}

function drawRecord() {
  drawPoolNote();
  drawExploiters();
  const rows = recordRows();
  drawSrcNote(rows);
  const {k, dir} = S.sort;
  rows.sort((a, b) => {
    if (a.inPool !== b.inPool) return a.inPool ? -1 : 1;   // 지금 풀에 있는 상대가 위
    if (a.fixed !== b.fixed) return a.fixed ? -1 : 1;      // 그중 고정 상대가 맨 위
    // 좌석 없는 구간에서는 **최신 은퇴순**이다.  방금 나간 상대가 지금 실력에
    // 대해 가장 많은 것을 말해 준다 -- 옛날에 은퇴한 것은 그때의 나에 대한
    // 얘기이고, 그 사이 내가 어떻게 변했는지는 말해 주지 않는다.
    // 은퇴 이터가 같으면(한 재배치에서 여러 명이 나가면) 아래 정렬 기준으로 간다.
    if (!a.inPool && !b.inPool && a.retiredIt !== b.retiredIt) {
      if (a.retiredIt === null) return 1;        // 은퇴가 아닌 것(보관)은 아래
      if (b.retiredIt === null) return -1;
      return b.retiredIt - a.retiredIt;          // 큰 것(최근)이 위
    }
    if (k === "key") return dir * String(a.key).localeCompare(String(b.key));
    const val = (r) => r[k] ?? null;
    const av = val(a), bv = val(b);
    if (av === null) return 1;                       // 값 없는 행은 항상 아래
    if (bv === null) return -1;
    return dir * (av - bv) || String(a.key).localeCompare(String(b.key));
  });
  syncTable(rows);
  document.querySelectorAll("#record th[data-sort]").forEach(th => {
    const on = th.dataset.sort === k;
    th.classList.toggle("sorted", on);
    th.dataset.dir = on ? (dir > 0 ? "asc" : "desc") : "";
  });
}

/** 비중 한 칸.  `null` 은 **0 % 가 아니라 "아직 없음"** 이라 `-` 로 적는다. */
const pct = v => (v === null || v === undefined ? "-" : `${(100 * v).toFixed(0)}%`);

/** 열 머리글에 넣을 표본 수.  없으면 `-` (0 으로 찍지 않는다). */
const num0 = v => (v === null || v === undefined || !isFinite(v))
  ? "-" : Math.round(v).toLocaleString();

/** 착취자 자리 이름 -> 화면 이름 (2026-11-21).  `expsnap_<자리>@<이터>` 는 그 이터의 이름,
 *  `exp:<자리>` · `exp_<자리>` 는 지금 이름.  접두사 없는 맨 이름 (teamA_aggro 의 aggro 등) 은 그대로. */
/** 라이벌 태그 -> 화면 이름 (12-02): 제출본 · 학습 풀 스냅샷 · 착취자 사본 */
function rivalName(k) {
  if (typeof k !== "string" || !k.startsWith("rival_")) return null;
  let m;
  if ((m = k.match(/^rival_submit_\w*?_it(\d+)/))) return `제출본 종이비행기 (${(+m[1]).toLocaleString()})`;
  if ((m = k.match(/^rival_pool\d*_\w*?_it(\d+)/))) return `풀 스냅샷 ${(+m[1]).toLocaleString()}`;
  if ((m = k.match(/^rival_xs_([A-Za-z0-9_]+?)_it(\d+)/))) {
    const n = globalThis.expName ? globalThis.expName("exp/" + m[1]) : m[1];
    return `${String(n).replace(/^착취 /, "착취 사본 ")} @${(+m[2]).toLocaleString()}`;
  }
  return null;
}

globalThis.expName = function (s) {
  if (typeof s !== "string") return s;
  const H = globalThis.EXP_HIST || {};
  const lab = (t, it) => {
    const h = H[t];
    if (!h || !h.length) return null;
    let v = h[0][1];
    for (const [i, n] of h) if (it === undefined || it >= i) v = n;
    return v;
  };
  // 자리 이름은 이름표 기록 (`EXP_HIST`, exploiters.yaml) 에 있는 것 전부 -- 11-30 출력층 착취자 (h_cont 등) 도
  return s.replace(/(expsnap_|exp:|exp_|exp\/)([A-Za-z0-9_]+?)(@(\d+))?(?=$|[^A-Za-z0-9_])/g, (m, pre, t, at, it) => {
    const n = lab(t, at ? Number(it) : undefined);
    return n ? `착취 ${n}${at || ""}` : m;
  });
};

const CELLS = [
  ["key", r => rivalName(r.key) || globalThis.expName(r.key), ""],
  // 🔴 현역 / 은퇴 / 보관.  좌석이 없는 줄이 **왜** 없는지를 여기서 말한다.
  // 옛 실행에는 `league.status` 가 없어 `-` 다 (열이 비어도 표는 안 깨진다).
  ["status", r => (r.status ? nameOf(POOL_STATUS, r.status) : "-"), "status"],
  // 목표 / 실제.  졸업한 상대는 목표가 없지만(`-`) 실제로 만난 비중은 찍는다 --
  // 안 찍으면 창 안에 남아 있는 옛 판만큼 보이는 합이 100 % 에 못 미친다.
  //
  // 🔴 **`0 %` 와 "아직 없음" 은 다르다.**  `self@3150` 은 방금 찍힌 스냅샷이라
  // 좌석은 받았는데 판이 아직 안 끝났다 (판 하나가 42 이터다) -- 정상인데
  // `0 %` 로 적으면 "붙여 놓고 한 판도 안 돌린다" 로 읽힌다.  창에 판이 하나도
  // 없으면 `met` 이 `null` 이고 (`recordRows` 의 `metOf`) 그때는 `-` 다.
  ["share", r => (r.share === null
    ? (r.met ? `- / ${pct(r.met)}` : "-")
    : `${(100 * r.share).toFixed(0)} / ${pct(r.met)}`), "share"],
  // -- 여기부터 잘린 표본 ---------------------------------------------------
  // 졸업한 상대는 얼린 판 수 / 통산 판 수
  ["n", r => (r.frozen ? `${r.n} / ${r.total}` : r.n), "smp"],
  // kill/died/draw 를 한 칸에.  판수와 비율을 같이 -- 비율만으로는 3 판 2승과
  // 100 판 67승을 구분할 수 없고, 판수만으로는 서로 비교가 안 된다.
  // 퍼센트로 적는다 (판수는 `eps` 칸).  개수로 적으면 창이 100 판인 Main 에서만
  // 우연히 퍼센트와 같아 보여, 판수가 다른 착취자 화면에서 눈금이 바뀐 것처럼 읽혔다.
  ["wld", r => (r.n
    ? [r.win, r.loss, r.draw].map(v => `${(100 * v / r.n).toFixed(0)}%`).join(" / ")
    : "-"), "wld smp"],
  ["tkill", r => (r.tkill === null || r.tkill === undefined || !isFinite(r.tkill))
    ? "-" : r.tkill.toFixed(1), "smp"],
  // 🔴 **`0.0` 과 `-` 는 다르다** (2026-09-18).  이 둘은 표본 판의 평균인데
  // (`recordRows` 의 `avg`, 서버 `/api/opponents` 의 `wez`/`track`) 분모가 0 이면
  // 평균이 없다.  그런데도 `r.wez.toFixed(1)` 이 분기 없이 찍혀서 **판이 한 줄도
  // 없는 줄에 `0.0` 이 떴다** -- "재 봤더니 0 초" 라는 거짓말이다.  실측:
  // 착취자 화면의 `main@4908` 줄(eps 0)과 Main 화면의 `self@4977`(방금 들어온
  // 스냅샷)이 둘 다 `0.0 / 0.0` 이었다.  같은 줄의 wld·rate·t_kill 은 이미
  // `-` 였으니 한 줄 안에서 두 규칙이 섞여 있던 셈이다.
  //
  // 왜 비었는지는 줄 툴팁(`syncTable`)과 표 위 안내줄(`drawSrcNote`)이 적는다.
  ["wez", r => (r.n && Number.isFinite(r.wez) ? r.wez.toFixed(1) : "-"), "smp"],
  ["track", r => (r.n && Number.isFinite(r.track) ? r.track.toFixed(1) : "-"), "smp"],
];
const NCOL = CELLS.length + 1;               // + 스파크라인

/** <tr> 를 재사용한다.  3 초마다 표를 통째로 다시 만들면 정렬 하이라이트도,
 *  마우스가 얹힌 행도, 스파크라인 캔버스도 매번 날아간다. */
function syncTable(rows) {
  const tb = document.querySelector("#record tbody");
  // 착취자는 상대가 얼린 Main 하나뿐이라 이 표가 **영영** 빈다.  "기록이 없습니다"
  // 로 두면 기록이 빠진 것처럼 읽힌다 -- 왜 없는지를 적는다.
  const msg = !S.loaded ? "불러오는 중..."
    : expOf(S.run) ? "상대 하나 (얼린 Main) — 위 착취자 vs Main 표 참고"
    : "상대 전적 없음";
  if (!rows.length) {
    if (S.pager) S.pager.remove();          // 빈 표에 페이지 번호가 남으면 안 된다
    if (!tb.firstElementChild || !tb.firstElementChild.classList.contains("empty")) {
      tb.innerHTML = `<tr class="empty"><td colspan="${NCOL}">${msg}</td></tr>`;
    } else {
      setText(tb.firstElementChild.firstElementChild, msg);
    }
    S.rows.clear();
    return;
  }
  const empty = tb.querySelector("tr.empty");
  if (empty) { empty.remove(); S.rows.clear(); }

  const seen = new Set();
  const heads = S.heads || (S.heads = {});
  const head = (key, text) => {
    if (!heads[key]) {
      const tr = document.createElement("tr");
      tr.className = "sep";
      tr.innerHTML = `<td colspan="${NCOL}"></td>`;
      heads[key] = tr;
    }
    // 🔴 **글자를 매번 맞춘다.**  전에는 한 번 만든 줄을 그대로 다시 붙여서,
    // 실행을 바꿔도 머리말이 처음 본 실행의 문장에 머물렀다 (좌석이 있는 실행을
    // 보다가 없는 실행으로 넘어가면 "은퇴 · 졸업" 이 그대로 따라왔다).
    const td = heads[key].firstElementChild;
    if (td.innerHTML !== text) td.innerHTML = text;
    tb.appendChild(heads[key]);
  };
  // 🔴 **좌석 없는 줄만 페이지로 나눈다** (2026-09-18).  현역은 한눈에 다 보여야
  // 하는 목록이고 (좌석을 받은 상대는 몇 명뿐이다), 끝없이 쌓이는 것은 은퇴·보관
  // 쪽이다.  정렬은 이미 **최신 은퇴가 위**라 (`drawRecord` 의 `retiredIt` 갈래)
  // 1 페이지가 가장 최근 은퇴다.
  const seated = rows.filter(r => r.inPool);
  const out = rows.filter(r => !r.inPool);
  const pages = Math.max(1, Math.ceil(out.length / PAGE_N));
  // 🔴 **빈 페이지에 갇히지 않게 한다.**  목록이 줄어 페이지 수가 빠지면
  // (4 페이지를 보다가 총 3 페이지가 되면) 그 자리에 아무것도 없다.
  if (S.page > pages) S.page = pages;
  if (S.page < 1) S.page = 1;
  const from = (S.page - 1) * PAGE_N;
  // 11-29 사용자: "좌석 없음 칸 이제 쓸모없어" -- 좌석 있는 상대만 (라이벌 1,800 개가 다 좌석에 앉는다)
  // 12-02 사용자 "자가대전 좌석에 착취자가 있으면 안 되지": 지금 착취자 본체 (`exp/<이름>`, 착취자 좌석) 를 자가대전 앞에 따로 묶는다
  const isExpBody = r => String(r.key).startsWith("exp/");
  // 학습 풀 (라이벌, `rival_*`) 은 고정 목록에 안 실린 것도 고정 칸에 둔다 -- 안 그러면 자가대전 머리말 밑으로 내려간다
  const isPoolRow = r => r.fixed || String(r.key).startsWith("rival_") || String(r.key).startsWith("학습 풀");
  const shown = [...seated.filter(isPoolRow), ...seated.filter(r => !isPoolRow(r) && isExpBody(r)),
                 ...seated.filter(r => !isPoolRow(r) && !isExpBody(r))];

  const anyFixed = rows.some(r => r.fixed);
  //: 판 하나가 몇 이터인가.  서버가 `t_max·decision_hz / n_steps` 로 계산해 준다
  //: (`server._first_ep_it`).  툴팁에 박지 않는다 -- 63 -> 42 로 바뀐 적이 있다.
  const firstEpIt = (S.runs.find(r => r.name === S.run) || {}).first_ep_it || 0;
  // 🔴 **`self@n` 의 `@n` 은 화면 이터가 아니다.**  리그의 날것 카운터로 붙인
  // 이름이라 되감긴 줄만큼 앞서 있고, 그래서 최신 스냅샷 이름이 지금 이터보다
  // 미래로 보인다.  **그 이름이 실제로 쓰이는 자리 바로 위**에 적는다 -- 전에는
  // 표 위 배너에 있어서 무엇에 대한 말인지 짝지어야 했다.
  const rawIt = +((cur().league || {}).it), screenIt = (cur().ups || []).length;
  const axisNote = (isFinite(rawIt) && screenIt && rawIt !== screenIt)
    ? `  —  self@n 은 리그 날것 이터 (지금 ${rawIt.toLocaleString()} · ` +
      `화면 ${screenIt.toLocaleString()})` : "";
  let selfDone = false, outDone = false, expDone = false;
  const _rest = new Set(Object.entries(cur().exp || {}).filter(([, e]) => e && e.resting).map(([n]) => n));
  for (const r of shown) {
    if (r.inPool && !isPoolRow(r) && isExpBody(r) && !expDone) {
      expDone = true;
      head("exp", "착취자 본체 (지금 착취자 -- 학습 중이거나 약점을 찾아 쉬는 중) — 학습 모델의 착취자 좌석 · 이름에 @숫자 없음" +
        (_rest.size ? ` · 쉬는 중 ${[..._rest].join(", ")}` : ""));
    }
    if (anyFixed && r.inPool && !isPoolRow(r) && !isExpBody(r) && !selfDone) {
      selfDone = true;
      head("self", "자가대전 좌석" + axisNote);
    }
    if (!r.inPool && !outDone) {               // 좌석이 없는 구간의 머리말 한 줄
      outDone = true;
      // 🔴 **좌석 배분을 쓰는 실행에서만 "은퇴/보관/졸업" 이라고 적는다.**
      // `pool_w.json` 이 없는 실행(옛 실행 · CPU 경로)은 좌석이라는 것 자체가
      // 없어서 **모든 상대**가 이 머리말 밑으로 떨어졌다 -- 한 번도 은퇴한 적
      // 없는 상대에게 "이긴다고 말할 수 있어 좌석만 뺐다" 가 붙어 있었다.
      // 🔴 **머리말에도 분모를 적는다.**  페이지로 나누는 순간 "이게 전부인가"
      // 가 화면에서 사라진다 -- 지금 보는 줄 수와 전체 수를 같이 적는다.
      const span = out.length
        ? `  —  ${(from + 1).toLocaleString()}~` +
          `${Math.min(out.length, from + PAGE_N).toLocaleString()} / ` +
          `${out.length.toLocaleString()} · 은퇴 이터 최신순`
        : "";
      head("out", (cur().league ? "좌석 없음 — 은퇴 · 보관 · 얼림"
        : "좌석 없음 — pool_w.json 없음 (목표 비중 없음)") + span +
        // 현역 머리줄이 안 그려지는 실행(고정 상대가 없는 경우)에서는 축 설명이
        // 사라지므로 여기 붙인다 -- `self@n` 은 이 구간에도 있다.
        (selfDone ? "" : axisNote));
    }
    seen.add(r.key);
    let e = S.rows.get(r.key);
    if (!e) {
      const tr = document.createElement("tr");
      tr.innerHTML = CELLS.map(([, , cls]) => `<td class="${cls}"></td>`).join("") +
        `<td class="spark"><canvas width="180" height="44"></canvas></td>`;
      e = {tr, td: [...tr.children], cv: tr.querySelector("canvas")};
      S.rows.set(r.key, e);
    }
    CELLS.forEach(([, f], i) => setText(e.td[i], f(r)));
    e.tr.classList.toggle("out", !r.inPool);
    // 🔴 `why` 가 있으면 그것이 먼저다 -- 은퇴·복귀·망각의 사유 한 줄이고,
    // 화면에서 **좌석이 없어진 이유**를 읽을 수 있는 유일한 자리다.
    e.tr.title = r.why
      || (r.frozen
        ? `나갈 때 얼림 · 최근 ${r.n} 판`
        // 🔴 **좌석은 받았는데 실제 비중이 `-`** -- 방금 풀에 들어온 상대다.
        // 판 하나가 여러 이터라 스냅샷 직후 한 창 동안은 정상적으로 빈다.
        // 이것을 안 적으면 화면이 "붙여 놓고 한 판도 안 돌린다" 로 읽힌다.
        // 🔴 "42 이터" 를 박지 않는다 -- 그 수는 `t_max·decision_hz / n_steps` 라
        // 설정이 바뀌면 같이 바뀐다 (실제로 63 -> 42 로 바뀐 적이 있다).
        // 서버가 `first_ep_it` 로 계산해 실행 줄에 실어 준다.
        : (r.share && (r.met === null || r.met === undefined)
          ? "좌석 있음 · 창 안에 판 없음"
            + (firstEpIt ? ` (1 판 ≈ ${firstEpIt} 이터)` : "")
          : (!r.pop && r.share
            ? "좌석 있음 · 아직 기록 없음"
            : (!r.n && r.pop ? "모집단만 · 판 표본에 없음" : ""))));
    e.tr.classList.toggle("retired", r.status === "retired");
    e.tr.classList.toggle("fixedfoe", !!r.fixed);
    sparkline(e.cv, r.trend);
    tb.appendChild(e.tr);                      // 이미 있으면 자리만 옮긴다
  }
  if (!selfDone && heads.self) heads.self.remove();
  if (!outDone && heads.out) heads.out.remove();
  drawPager(tb, out, pages);
  // 🔴 **이 페이지에 없는 줄과 이 실행에 없는 줄은 다르다.**  앞엣것은 DOM 에서만
  // 떼고 <tr> 는 들고 있는다 -- 다시 그 페이지로 돌아갔을 때 스파크라인 캔버스를
  // 새로 그리지 않아도 된다.  뒤엣것(실행을 바꿔 사라진 상대)만 버린다.
  const all = new Set(rows.map(r => r.key));
  for (const [k, e] of S.rows) {
    if (!seen.has(k)) e.tr.remove();
    if (!all.has(k)) S.rows.delete(k);
  }
}

/** 표 맨 아래 페이지 번호.
 *
 *  🔴 **페이지가 하나뿐이면 아무것도 띄우지 않는다.**  없어도 되는 것을 띄우면
 *  그 자체가 소음이다.
 *  🔴 **총계를 반드시 같이 적는다.**  페이지를 나누는 순간 "이게 전부인가" 가
 *  화면에서 사라진다 -- 이 저장소의 "숫자에는 분모가 따라붙는다" 규칙 그대로다.
 *  🔴 <tr> 하나를 재사용하고 **글자만 갈아끼운다.**  3 초 폴링마다 다시 만들면
 *  마우스가 얹힌 버튼도 포커스도 매번 날아간다 (`syncTable` 과 같은 이유). */
function drawPager(tb, out, pages) {
  let p = S.pager;
  if (pages <= 1) { if (p) p.remove(); return; }
  if (!p) {
    p = S.pager = document.createElement("tr");
    p.className = "pagerrow";
    p.innerHTML = `<td colspan="${NCOL}"><div class="pager"></div></td>`;
  }
  const n = k => out.filter(r => r.status === k).length;
  const ret = n("retired"), arc = n("archive");
  const etc = out.length - ret - arc;
  // 🔴 내역은 **있을 때만** 적는다.  좌석 배분이 없는 실행(`pool_w.json` 이 없는
  // 옛 실행·CPU 경로)은 `status` 자체가 없어 "은퇴 0 · 보관 0" 이 뜨는데, 그것은
  // "아무도 은퇴 안 했다" 가 아니라 **그 구분이 없는 실행**이라는 뜻이다.
  const sum = (ret || arc)
    ? " (" + [`은퇴 ${ret.toLocaleString()}`, `보관 ${arc.toLocaleString()}`]
        .concat(etc > 0 ? [`기타 ${etc.toLocaleString()}`] : []).join(" · ") + ")"
    : (cur().league ? "" : " · pool_w.json 없음");
  // 페이지가 많아지면 번호를 다 늘어놓을 수 없다 -- 처음·끝·지금 둘레만 둔다.
  const near = new Set([1, pages, S.page, S.page - 1, S.page + 1,
                        S.page - 2, S.page + 2].filter(v => v >= 1 && v <= pages));
  const nums = [...near].sort((a, b) => a - b);
  const btn = (v, txt, on, dis, tip) =>
    `<button type="button" data-page="${v}"${on ? ' class="on"' : ""}` +
    `${dis ? " disabled" : ""}${tip ? ` title="${tip}"` : ""}>${txt}</button>`;
  let bits = "";
  let prev = 0;
  for (const v of nums) {
    if (v - prev > 1) bits += `<span class="gap">…</span>`;
    bits += btn(v, v, v === S.page, false, "");
    prev = v;
  }
  const html =
    `<span class="lbl">페이지 ${S.page} / ${pages} · <b>좌석 없음 ` +
    `${out.length.toLocaleString()}</b>${sum}</span>` +
    btn(S.page - 1, "‹ 이전", false, S.page <= 1, "") +
    bits +
    btn(S.page + 1, "다음 ›", false, S.page >= pages, "");
  const box = p.firstElementChild.firstElementChild;
  if (box.dataset.sig !== html) { box.dataset.sig = html; box.innerHTML = html; }
  tb.appendChild(p);
}

/** 상대별 최근 추이 -- 창 안의 에피소드를 순서대로 놓고 이동 승률을 그린다.
 *  가로 점선이 50%.  에피소드가 적으면 이동창도 같이 줄어든다. */
function sparkline(cv, wins) {
  const dpr = devicePixelRatio || 1;
  const w = 90, h = 22;
  if (cv.width !== Math.round(w * dpr)) {
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
  }
  const g = cv.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  if (wins.length < 2) {
    g.fillStyle = INK.dim; g.font = "10px system-ui, sans-serif"; g.textAlign = "center";
    g.fillText(wins.length ? (wins[0] ? "승" : "패") : "-", w / 2, h / 2 + 3);
    return;
  }
  const win = Math.max(2, Math.min(10, Math.ceil(wins.length / 4)));
  const pts = [];
  let hit = 0;
  wins.forEach((v, i) => {
    hit += v;
    if (i >= win) hit -= wins[i - win];
    pts.push(hit / Math.min(i + 1, win));
  });
  const X = i => 1 + (w - 2) * i / (pts.length - 1);
  const Y = v => h - 2 - (h - 4) * v;

  g.strokeStyle = INK.zero; g.setLineDash([2, 2]); g.lineWidth = 1;
  g.beginPath(); g.moveTo(0, Math.round(Y(.5)) + .5); g.lineTo(w, Math.round(Y(.5)) + .5);
  g.stroke(); g.setLineDash([]);

  const lastV = pts[pts.length - 1];
  g.strokeStyle = lastV >= .5 ? "#4ade80" : "#f87171";
  g.lineWidth = 1.4;
  g.beginPath();
  pts.forEach((v, i) => (i ? g.lineTo(X(i), Y(v)) : g.moveTo(X(i), Y(v))));
  g.stroke();
  g.fillStyle = g.strokeStyle;
  g.beginPath(); g.arc(X(pts.length - 1), Y(lastV), 2, 0, 7); g.fill();
}

// ---------------------------------------------------------------- 배선

const markAxis = () => document.querySelectorAll(".xax").forEach(
  b => b.classList.toggle("on", b.dataset.x === S.xax));

function setWin(idx) {
  const v = WIN_STOPS[Math.max(0, Math.min(WIN_STOPS.length - 1, idx))];
  S.all = !isFinite(v);
  S.win = S.all ? Infinity : v;
  setText($("win-label"), S.all ? "전체" : `${v} 판`);
  draw();
}

function bind() {
  document.querySelectorAll(".tab").forEach(b => b.onclick = () => {
    b.blur();
    document.querySelectorAll(".tab").forEach(x => x.classList.toggle("on", x === b));
    document.querySelectorAll(".panel").forEach(p =>
      p.classList.toggle("on", p.id === `panel-${b.dataset.tab}`));
    document.body.classList.toggle("tab-sim", b.dataset.tab === "sim");
    if (b.dataset.tab === "replay") import("/replay.js").then(m => m.open(S.run));
    else if (b.dataset.tab === "sim") import("/sim.js").then(m => m.open());
    else if (b.dataset.tab === "tourney") import("/tourney.js").then(m => m.open());
    else draw(true);                       // 숨어 있는 동안 캔버스 크기가 0 이었다
  });

  // 머리줄의 선택 상자와 칩 목록은 **같은 하나**를 고른다.
  const choose = name => {
    if (!name || name === S.run) return;
    pick(name, true);
    drawRunPicker();
    draw();                                // 폴링을 기다리지 않고 바로 바뀐다
    poll();
    if ($("panel-replay").classList.contains("on")) {
      import("/replay.js").then(m => m.open(S.run));
    }
  };

  $("run").onchange = e => choose(e.target.value);

  // 🔴 **클릭 한 개로 실행 하나.**  전에는 체크박스로 여러 개를 겹쳐 봤는데,
  // 보고 있는 것이 무엇인지 한눈에 안 들어왔다.  겹쳐 보기 코드는 지우지 않고
  // (`S.sel` · `active()`) 고르는 방법만 단일 선택으로 바꿨다.
  // 두 줄(실행 / 착취자)이 **같은 하나**를 고른다.
  const onPick = e => {
    const b = e.target.closest("button[data-run]");
    if (b) { b.blur(); choose(b.dataset.run); }
  };
  $("runsel").onclick = onPick;
  $("runsel-exp").onclick = onPick;
  $("runsel-lab").onclick = onPick;

  $("win").oninput = e => setWin(+e.target.value);

  // 시점 커서.  오른쪽 끝이면 "최신" 으로 되돌린다 -- 그래야 학습이 계속되는
  // 동안 화면이 따라간다.  재생 목록은 이터로 거르므로 같이 다시 읽힌다.
  $("cursor").oninput = e => {
    const v = Math.max(1, +e.target.value);
    S.cursor = v >= maxIter() ? null : v;
    S.sig = "";
    draw();
    if ($("panel-replay").classList.contains("on")) {
      import("/replay.js").then(m => m.rescan && m.rescan());
    }
  };
  $("cursor-now").onclick = () => {
    S.cursor = null;
    S.sig = "";
    draw();
    if ($("panel-replay").classList.contains("on")) {
      import("/replay.js").then(m => m.rescan && m.rescan());
    }
  };

  // EMA 막대.  1 이면 원본만, 그 위로는 원본을 옅게 깔고 EMA 를 굵게 얹는다.
  $("ema").oninput = e => {
    S.ema = Math.max(1, Math.min(32, +e.target.value));
    localStorage.setItem("viewer.ema", String(S.ema));   // 새로고침해도 지킨다
    draw();
  };

  document.querySelectorAll(".xax").forEach(b => b.onclick = () => {
    b.blur();
    S.xax = b.dataset.x;
    localStorage.setItem("viewer.xax", S.xax);   // 새로고침해도 고른 축을 지킨다
    markAxis();
    draw();
  });
  markAxis();

  document.querySelectorAll("#record th[data-sort]").forEach(th => th.onclick = () => {
    const k = th.dataset.sort;
    // 이름은 오름차순이, 숫자는 내림차순이 처음에 보고 싶은 쪽이다
    if (S.sort.k === k) S.sort.dir *= -1;
    else S.sort = {k, dir: k === "key" ? 1 : -1};
    S.page = 1;                 // 순서가 바뀌면 "1 페이지가 맨 앞" 이 다시 맞다
    draw();
  });

  // 🔴 페이지 버튼은 **위임으로** 받는다.  버튼 자체는 3 초마다 글자가 갈리므로
  // 버튼에 직접 걸면 갈아끼울 때마다 다시 걸어야 한다.
  document.querySelector("#record tbody").onclick = e => {
    const b = e.target.closest("button[data-page]");
    if (!b || b.disabled) return;
    b.blur();
    S.page = Math.max(1, +b.dataset.page || 1);
    S.sig = "";                 // 폴링을 기다리지 않고 바로 넘어간다
    draw();
  };

  let raf = 0;
  addEventListener("resize", () => {
    cancelAnimationFrame(raf);
    raf = requestAnimationFrame(() => drawCharts());
  });
}

/** 재생 탭이 "이 시점 근처" 를 거를 때 쓴다.  replay.js 가 이 모듈을 정적으로
 *  들여오는데, app.js 는 진입 모듈이라 그때는 이미 평가가 끝나 있다. */
export function cursorInfo() {
  return {iter: curIter(), max: maxIter(), rollout: rolloutOf(S.run),
          scrubbing: S.cursor !== null};
}

/** 재생 탭이 판의 `step` 을 이터로 옮길 때 쓴다.  나눗셈은 틀린다 (`iterOfStep`). */
export {iterOfStep};

// 서버가 잠깐 끊기는 것(재시작 등)은 상태줄에만 적고 넘어간다 -- 다음 폴링에서 낫는다
const tryRuns = () => refreshRuns().catch(e => setStatus(`실행 목록 오류: ${e.message}`));

bind();
setWin(+$("win").value);
tryRuns().then(poll);
setInterval(() => { if (!document.hidden) poll(); }, POLL_MS);
setInterval(() => { if (!document.hidden) tryRuns(); }, 15000);


// ---------------------------------------------------------------- 검증 (eval.txt)
// 한 시간마다 고정 상대 · 검증 모델 6 개와 100 판씩.  검증 점수 = 검증 모델(이름이 team 으로 시작) 상대 승 - 패 합.
// 자격 = ace 99 승 이상, 연습1 · 연습2 승 > 패.  자격 통과 중 점수 최고 줄을 강조한다.
// 검증 표는 스냅샷이 수백 줄로 쌓인다 (100 이터마다) -- 한 쪽에 EVAL_PAGE 줄씩, 최신이 첫 쪽.
const EVAL_PAGE = 15;
let evalPage = 0, evalLast = null;
function evalGo(d) { evalPage = Math.max(0, evalPage + d); if (evalLast) renderEvals(evalLast); }
async function pollEvals() {
  let got;
  try { got = await get("/api/evals"); } catch (e) { return; }
  evalLast = got;
  renderEvals(got);
  renderSpawnPanel(got);
}
// 12-02 사용자 "출발별 승률이 그렇게 (회차 x 출발) 나오게" -- 검증 회차마다 대회 다섯 출발의 승 / 패 / 무 %.
// 상대 묶음 (팀6 · BT · 전체) 을 고른다.  출발 기록 (val_games) 이 있는 회차만.
const SPAWN_COLS = [["a", "나란히"], ["b", "나란히 바꿈"], ["c", "추격 (우리가 쫓음)"], ["d", "추격 바꿈 (우리가 쫓김)"], ["h", "정면"]];   // 12-02 15시 사용자 "바둑판도 빼자" (학습 · 검증 출발 = 교수님 다섯만)
const SPAWN_GROUPS = [["team", "검증 6 (팀6)", o => o.startsWith("team")], ["bt", "BT 봇", o => /^bt\d*$/.test(o)],
                      ["all", "전체 상대", o => true]];
let spawnGroup = "team", spawnPage = 0;
function renderSpawnPanel(got) {
  const panel = document.getElementById("spawn-panel");
  if (!panel) return;
  const ev = ((got && got.evals) || []).filter(e => e.spawn);
  if (!ev.length) { panel.hidden = true; return; }
  panel.hidden = false;
  const sel = document.getElementById("spawn-group");
  if (sel && !sel.options.length) {
    sel.innerHTML = SPAWN_GROUPS.map(([v, t]) => `<option value="${v}">${t}</option>`).join("");
    sel.value = spawnGroup;
    sel.onchange = () => { spawnGroup = sel.value; spawnPage = 0; renderSpawnPanel(evalLast); };
  }
  const g = SPAWN_GROUPS.find(x => x[0] === spawnGroup) || SPAWN_GROUPS[0];
  const wld = (w, l, n, cls) => {
    if (!n) return `<td class='zero ${cls || ""}'>-</td>`;
    const d = n - w - l, p = x => Math.round(100 * x / n);
    return `<td class="wld ${cls || ""}" title="${w}승 ${l}패 ${d}무 / ${n}판"><span class="pos">${p(w)}</span>` +
      `<span class="sep">/</span><span class="neg">${p(l)}</span><span class="sep">/</span><span class="zero">${p(d)}</span></td>`;
  };
  const rows = ev.map(e => {
    const tot = {}, all = [0, 0, 0];
    for (const [opp, byk] of Object.entries(e.spawn)) {
      if (!g[2](opp)) continue;
      for (const [k, c] of Object.entries(byk)) {
        const t = tot[k] || (tot[k] = [0, 0, 0]);
        t[0] += c[0]; t[1] += c[1]; t[2] += c[2];
        all[0] += c[0]; all[1] += c[1]; all[2] += c[2];
      }
    }
    return { e, tot, all };
  }).reverse();
  const PAGE = 15, pages = Math.max(1, Math.ceil(rows.length / PAGE));
  spawnPage = Math.min(spawnPage, pages - 1);
  const shown = rows.slice(spawnPage * PAGE, (spawnPage + 1) * PAGE);
  const pager = document.getElementById("spawn-pager");
  if (pager) {
    pager.innerHTML = `<button type="button" ${spawnPage <= 0 ? "disabled" : ""} data-d="-1">◀ 최신 쪽</button>` +
      `<span class="runtag">${spawnPage + 1} / ${pages} 쪽</span>` +
      `<button type="button" ${spawnPage >= pages - 1 ? "disabled" : ""} data-d="1">이전 쪽 ▶</button>`;
    pager.querySelectorAll("button").forEach(b => { b.onclick = () => { spawnPage = Math.max(0, spawnPage + +b.dataset.d); renderSpawnPanel(evalLast); }; });
  }
  const head = "<tr><th>우리 모델 (이터)</th><th class='grp'>전체</th>" + SPAWN_COLS.map(([, t]) => `<th class="grp">${t}</th>`).join("") + "</tr>";
  const body = shown.map(({ e, tot, all }) =>
    `<tr><td>${e.name} <span class="noq">${e.time}</span></td>${wld(all[0], all[1], all[2], "l")}` +
    SPAWN_COLS.map(([k]) => { const t = tot[k]; return t ? wld(t[0], t[1], t[2], "l") : "<td class='zero l'>-</td>"; }).join("") + "</tr>").join("");
  document.getElementById("spawn-table").innerHTML = `<thead>${head}</thead><tbody>${body}</tbody>`;
  document.getElementById("spawn-note").textContent = `${g[1]} 상대 판만 · 칸 = 승 / 패 / 무 % (초록 / 빨강 / 회색), 마우스를 올리면 판 수 · 최신이 위`;
}
// 12-02 사용자 "검증도 스폰별로 승률을 골라서" -- 출발 고르기 (val_kernel.start_code 글자).  "" = 전체
const EVAL_SPAWN = [["", "전체"], ["a", "나란히"], ["b", "나란히 바꿈"], ["c", "추격 (우리가 쫓음)"], ["d", "추격 바꿈 (우리가 쫓김)"], ["h", "정면"]];   // 12-02 15시 사용자 "바둑판도 빼자" (학습 · 검증 출발 = 교수님 다섯만)
let evalSpawn = "";
function spawnView(ev) {
  if (!evalSpawn) return ev;
  return ev.map(e => {
    const sp = e.spawn || {};
    return { ...e, rows: e.rows.map(r => {
      const c = (sp[r.opp] || {})[evalSpawn];
      return c ? { opp: r.opp, w: c[0], l: c[1], n: c[2] } : { opp: r.opp, w: 0, l: 0, n: 0 };
    }) };
  });
}
function renderEvals(got) {
  const sel = document.getElementById("eval-spawn");
  if (sel && !sel.options.length) {
    sel.innerHTML = EVAL_SPAWN.map(([v, t]) => `<option value="${v}">${t}</option>`).join("");
    sel.onchange = () => { evalSpawn = sel.value; evalPage = 0; if (evalLast) renderEvals(evalLast); };
  }
  const ev = spawnView((got && got.evals) || []);
  const panel = document.getElementById("eval-panel");
  if (!ev.length) { panel.hidden = true; return; }
  panel.hidden = false;
  const opps = [];
  for (const e of ev) for (const r of e.rows) if (!opps.includes(r.opp)) opps.push(r.opp);
  // 특별 검증 (이름이 특별_ 로 시작 -- 룰베이스 BT v1 · v2) 은 따로 묶어 맨 앞에 둔다
  const isSp = o => o.startsWith("특별_") || o.startsWith("재검_");
  renderSpecial(ev, isSp);
  for (let k = opps.length - 1; k >= 0; k--) if (isSp(opps[k])) opps.splice(k, 1);
  // 한 칸 = 승률 / 패율 / 무승부율 (%, 분모 = 그 상대와 둔 판 전부).
  const wld = (w, l, n) => {
    if (!n) return "<td class='zero'>-</td>";
    const d = n - w - l, p = x => Math.round(100 * x / n);
    return `<td class="wld" title="${w}승 ${l}패 ${d}무 / ${n}판"><span class="pos">${p(w)}</span>` +
      `<span class="sep">/</span><span class="neg">${p(l)}</span><span class="sep">/</span><span class="zero">${p(d)}</span></td>`;
  };
  const cell = (r, n) => {
    if (!r) return "<td class='zero'>-</td>";
    return wld(r.w, r.l, r.n ?? (n || 0));
  };
  const cnt = (rs, e) => rs.reduce((a, r) => a + (r.n ?? (e.n || 0)), 0);
  let best = null, bestS = -1e9;
  const rows = ev.map(e => {
    const by = Object.fromEntries(e.rows.map(r => [r.opp, r]));
    const val = e.rows.filter(r => r.opp.startsWith("team"));
    const score = val.reduce((a, r) => a + r.w - r.l, 0);
    const vw = val.reduce((a, r) => a + r.w, 0), vl = val.reduce((a, r) => a + r.l, 0);
    const vn = cnt(val, e);
    const rate = vn ? 100 * vw / vn : 0;
    const past = e.rows.filter(r => r.opp.startsWith("past_") || r.opp.startsWith("exp_"));
    const sp = e.rows.filter(r => isSp(r.opp));
    const sw = sp.reduce((a, r) => a + r.w, 0), sl = sp.reduce((a, r) => a + r.l, 0), sn = cnt(sp, e);
    const pw = past.reduce((a, r) => a + r.w, 0), pl = past.reduce((a, r) => a + r.l, 0);
    const pn = cnt(past, e);
    // 11-26: ace · 연습1 · 연습2 는 학습 고정 상대인 동안 검증에서 빠지고, 졸업하면 재검_ 으로 돌아온다
    const ace = by["ace"] || by["재검_ace"], p1 = by["연습1"] || by["재검_연습1"], p2 = by["연습2"] || by["재검_연습2"];
    const qna = !ace && !p1 && !p2;                       // 셋 다 학습 중 -- 자격을 잴 수 없다
    const q = !!(ace && ace.w >= 0.99 * (e.n || 100) && p1 && p1.w > p1.l && p2 && p2.w > p2.l);
    if (q && val.length && rate > bestS) { bestS = rate; best = e.name; }
    return { e, by, score, q, qna, nval: val.length, rate, vw, vl, vn, pw, pl, pn, sw, sl, sn };
  });
  const head = "<tr><th title='검사받는 우리 모델 (그 이터의 스냅샷)'>우리 모델 (이터)</th><th title='검증 모델 6 개 상대 전체'>검증 전체</th><th title='끝 방식 (12-03) -- 상대 전부, 판 비율: 격추승 / 판정승 (체력 판정 · 상대 실격) / 패 (격추패 + 판정패).  결판 승률만으로는 격추로 이기는지 체력으로 버티는지가 안 보인다'>끝 방식<br><small>격추승 / 판정승 / 패</small></th><th title='과거 학습 모델 (hunt/val_past) 상대 전체'>과거 전체</th><th title='ace 99 승 이상 · 연습1 · 연습2 승 > 패'>자격</th>" + opps.map(o => `<th>${o.replace(/^team/, "").replace(/^past_/, "과거 ").replace(/^exp_/, "착취 ")}</th>`).join("") + "</tr>";
  const pages = Math.max(1, Math.ceil(rows.length / EVAL_PAGE));
  evalPage = Math.min(evalPage, pages - 1);
  const shown = rows.slice().reverse().slice(evalPage * EVAL_PAGE, (evalPage + 1) * EVAL_PAGE);
  const pager = document.getElementById("eval-pager");
  if (pager) {
    pager.innerHTML = `<button type="button" ${evalPage <= 0 ? "disabled" : ""} data-d="-1">◀ 최신 쪽</button>` +
      `<span class="runtag">${evalPage + 1} / ${pages} 쪽 (우리 모델 ${rows.length} 개)</span>` +
      `<button type="button" ${evalPage >= pages - 1 ? "disabled" : ""} data-d="1">이전 쪽 ▶</button>`;
    pager.querySelectorAll("button").forEach(b => { b.onclick = () => evalGo(+b.dataset.d); });
  }
  // 끝 방식 칸 (12-03): 격추승 / 판정승 / 패 % -- ends.json 이 있는 회차만
  const endCell = e => {
    const a = e.ends && e.ends.all;
    if (!a || !a[5]) return "<td class='zero' title='끝 방식 기록 없음 (12-03 전 회차)'>-</td>";
    const p = x => Math.round(100 * x / a[5]);
    const t = e.ends.team || [];
    return `<td class="wld" title="상대 전부 ${a[5]}판: 격추승 ${a[0]} · 판정승 ${a[1]} · 격추패 ${a[2]} · 판정패 ${a[3]} · 무 ${a[4]}` +
      (t[5] ? `
팀6 ${t[5]}판: 격추승 ${t[0]} · 판정승 ${t[1]} · 격추패 ${t[2]} · 판정패 ${t[3]} · 무 ${t[4]}` : "") + `">` +
      `<span class="pos">${p(a[0])}</span><span class="sep">/</span><span class="pos" style="opacity:.6">${p(a[1])}</span>` +
      `<span class="sep">/</span><span class="neg">${p(a[2] + a[3])}</span></td>`;
  };
  const body = shown.map(({ e, by, score, q, qna, nval, rate, vw, vl, vn, pw, pl, pn, sw, sl, sn }, k) => {
    const sc = (!nval ? "<td class='zero'>…</td>" : wld(vw, vl, vn)) + endCell(e) + (pn ? wld(pw, pl, pn) : "<td class='zero'>-</td>");
    // 재는 방식 (출발 · 씨앗) 이 바로 아래 (더 이른) 줄과 다르면 줄 위에 구분선 -- 다른 방식의 숫자를 이어 비교하지 않게 (12-03)
    const older = shown[k + 1];
    const chg = older && (older.e.cfg || "") !== (e.cfg || "");
    return `<tr class="${e.name === best ? "best" : ""}${chg ? " cfgchg" : ""}"${chg ? ` title="재는 방식이 바뀐 줄: ${older.e.cfg} -> ${e.cfg} -- 위아래 숫자를 이어 비교하지 말 것"` : ""}>` +
      `<td>${e.name} <span class="noq">${e.time}</span> <span class="cfgtag">${e.cfg || ""}</span></td>${sc}<td class="${q ? "pos" : "noq"}" title="${qna ? "ace · 연습1 · 연습2 가 학습 고정 상대라 검증에서 빠져 있다" : ""}">${q ? "O" : qna ? "학습중" : "X"}</td>` +
      opps.map(o => cell(by[o], e.n)).join("") + "</tr>";
  }).join("");
  document.getElementById("eval-table").innerHTML = `<thead>${head}</thead><tbody>${body}</tbody>`;
  document.getElementById("eval-note").textContent = (best ? `최고 ${best} (검증 승률 ${bestS.toFixed(1)}%)` : "자격 통과 스냅샷 없음") + "  · 칸 = 승 / 패 / 무 % (초록 / 빨강 / 회색), 마우스를 올리면 판 수" +
    (evalSpawn ? `  · 출발: ${(EVAL_SPAWN.find(x => x[0] === evalSpawn) || [])[1]} 판만 (출발 기록이 있는 12-02 이후 회차)` : "");
}
// 재검증 (11-25) -- 학습에서 졸업한 고정 상대 (`재검_<이름>`) + 규칙 봇 bt3.  옛 `특별_<이름>` 행은 같은 열로 합친다.
// 검증 표와 같은 모양 (같은 칸 · 색 · 쪽 넘김), 보이는 쪽에 기록이 하나도 없는 열은 뺀다.
let spPage = 0, spLast = null;
function spGo(d) { spPage = Math.max(0, spPage + d); if (spLast) renderSpecial(...spLast); }
function renderSpecial(ev, isSp) {
  spLast = [ev, isSp];
  const panel = document.getElementById("sp-panel");
  const key = o => o.replace(/^(특별|재검)_/, "");
  const all = ev.filter(e => e.rows.some(r => isSp(r.opp)));
  if (!all.length) { panel.hidden = true; return; }
  panel.hidden = false;
  const td = (w, l, n) => {
    if (!n) return "<td class='zero'>-</td>";
    const d = n - w - l, p = x => Math.round(100 * x / n);
    return `<td class="wld" title="${w}승 ${l}패 ${d}무 / ${n}판"><span class="pos">${p(w)}</span>` +
      `<span class="sep">/</span><span class="neg">${p(l)}</span><span class="sep">/</span><span class="zero">${p(d)}</span></td>`;
  };
  const pages = Math.max(1, Math.ceil(all.length / EVAL_PAGE));
  spPage = Math.min(spPage, pages - 1);
  const shown = all.slice().reverse().slice(spPage * EVAL_PAGE, (spPage + 1) * EVAL_PAGE);
  const cols = [];
  for (const e of shown) for (const r of e.rows) if (isSp(r.opp) && !cols.includes(key(r.opp))) cols.push(key(r.opp));
  // bt3 (상시) 를 맨 끝, 졸업 상대를 앞에
  cols.sort((x, y) => (x === "bt3") - (y === "bt3"));
  const pager = document.getElementById("sp-pager");
  if (pager) {
    pager.innerHTML = `<button type="button" ${spPage <= 0 ? "disabled" : ""} data-d="-1">◀ 최신 쪽</button>` +
      `<span class="runtag">${spPage + 1} / ${pages} 쪽 (우리 모델 ${all.length} 개)</span>` +
      `<button type="button" ${spPage >= pages - 1 ? "disabled" : ""} data-d="1">이전 쪽 ▶</button>`;
    pager.querySelectorAll("button").forEach(b => { b.onclick = () => spGo(+b.dataset.d); });
  }
  const head = "<tr><th title='검사받는 우리 모델 (그 이터의 스냅샷)'>우리 모델 (이터)</th><th title='이 줄의 재검증 상대 전체'>재검증 전체</th>" +
    cols.map(c => `<th>${c.replace(/^exp_/, "착취 ").replace(/^share_policy_0(\d)_share$/, "연습$1")}</th>`).join("") + "</tr>";
  const body = shown.map(e => {
    const by = {};
    for (const r of e.rows) if (isSp(r.opp)) by[key(r.opp)] = r;
    const sp = Object.values(by);
    const w = sp.reduce((a, r) => a + r.w, 0), l = sp.reduce((a, r) => a + r.l, 0);
    return `<tr><td>${e.name} <span class="noq">${e.time}</span></td>${td(w, l, (e.n || 0) * sp.length)}` +
      cols.map(c => by[c] ? td(by[c].w, by[c].l, e.n || 0) : "<td class='zero'>-</td>").join("") + "</tr>";
  }).join("");
  document.getElementById("sp-table").innerHTML = `<thead>${head}</thead><tbody>${body}</tbody>`;
  document.getElementById("sp-note").textContent = "학습에서 졸업한 고정 상대 (최근 2 만 판 100.0 % 가 10 번 연속) + 규칙 봇 bt3 · 칸 = 승 / 패 / 무 %";
}
pollEvals();
setInterval(() => { if (!document.hidden) pollEvals(); }, 60000);
// ---------------------------------------------------------------------------
// 학습 기술 패널 (2026-11-26): 퀵스타터 · 고정 상대 졸업 · 흡수(킥스타팅) · 엔트로피.  /api/skills
// ---------------------------------------------------------------------------
async function pollSkills() {
  const panel = document.getElementById("skill-panel");
  const run = S.run || (S.runs.find(r => !r.kind) || {}).name;
  if (!panel || !run || /-exploiter-/.test(run)) { if (panel) panel.hidden = true; return; }
  let d;
  try { d = await get(`/api/skills?run=${encodeURIComponent(run)}`); } catch (e) { panel.hidden = true; return; }
  const esc = x => String(x).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
  const nm = t => esc(globalThis.expName ? globalThis.expName(t) : t).replace(/^exp_/, "착취 ");
  const pc = v => (v === null || v === undefined) ? "-" : `${(100 * v).toFixed(1)}%`;
  const bar = (v, line, hot) => `<div class="sk-bar"><i class="${hot ? "hot" : ""}" style="width:${Math.max(0, Math.min(100, 100 * (v || 0)))}%"></i>` +
    `<b style="left:calc(${100 * line}% - 1px)"></b></div>`;
  const cards = [];
  // 상대 풀 절반씩 줄이기 (12-01 사용자) -- 많이 넣고, 수렴하면 메인이 잘 이기는 절반을 빼고 어려운 알맹이만
  if (d.halving) {
    const h = d.halving;
    const pp = v => (v === null || v === undefined) ? "-" : `${v >= 0 ? "+" : ""}${(100 * v).toFixed(1)}%p`;
    const hs = h.hist || [];
    let spark = "";
    if (hs.length >= 2) {
      const W = 260, H = 46, xs = hs.map(x => x[0]), ys = hs.map(x => x[1]);
      const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys) - 0.005, y1 = Math.max(...ys) + 0.005;
      const pt = ([x, y]) => `${(W * (x - x0) / Math.max(1, x1 - x0)).toFixed(1)},${(H - H * (y - y0) / Math.max(1e-6, y1 - y0)).toFixed(1)}`;
      spark = `<svg class="sk-spark" viewBox="-4 -4 ${W + 8} ${H + 8}" width="100%" height="${H + 8}" preserveAspectRatio="none">` +
        `<polyline fill="none" stroke="currentColor" stroke-width="2" points="${hs.map(pt).join(" ")}"/>` +
        hs.map(q => `<circle cx="${pt(q).split(",")[0]}" cy="${pt(q).split(",")[1]}" r="2.5" fill="currentColor"><title>이터 ${q[0].toLocaleString()} · ${pc(q[1])}</title></circle>`).join("") +
        `</svg>`;
    }
    const gainOk = h.gain !== null && h.gain !== undefined;
    const plateau = gainOk && h.gain < h.eps;
    const fixed = h.auto === false;                 // 12-01 명단 고정 (가중치 코사인 98 % 무리마다 1등)
    const state = !h.on ? "꺼짐" : (fixed ? "명단 고정" : (h.n <= h.min ? "최소 인원" : (plateau ? "수렴 · 다음 교체에 절반" : "학습 중")));
    // 결과 칸 [승, 동시, 시간초과, 패] -- 시간초과는 점수 0 이라 "0 %" 가 진 건지 비긴 건지 같이 적는다
    const wdtl = r => r.wdtl ? ` <small class="dim">승 ${r.wdtl[0]} · 시간초과 ${r.wdtl[2]} · 패 ${r.wdtl[3]}</small>` : "";
    const rowsOf = (list, line) => (list || []).map(r => `<div class="sk-row" title="${esc(r.name)} · 창 ${(r.n || 0).toLocaleString()} 판` +
      (r.wdtl ? ` · 승 ${r.wdtl[0]} · 동시 ${r.wdtl[1]} · 시간초과 ${r.wdtl[2]} · 패 ${r.wdtl[3]}` : "") + `">` +
      `<span class="nm">${nm(r.name)}${wdtl(r)}</span>${bar(r.rate, line, (r.rate || 0) >= line)}<span class="pct">${pc(r.rate)}</span></div>`).join("");
    const logs = (h.log || []).filter(x => x.event === "halve").slice().reverse().map(x =>
      `<div class="sk-done"><b>단계 ${x.stage}</b> <span>이터 ${(x.it || 0).toLocaleString()} · ${(x.n_before || 0).toLocaleString()} → ${(x.n_after || 0).toLocaleString()} 명 · ` +
      `점수율 ${pc(x.score)} (최근 상승 ${pp(x.gain)}) · 남긴 쪽 최고 ${pc(x.keep_max_p)} · 뺀 쪽 최저 ${pc(x.drop_min_p)}</span></div>`).join("");
    const start = (h.log || []).find(x => x.event === "start");
    const ro = h.roster;
    cards.push(`<div class="skill"><h3>${fixed ? "상대 풀: 무리 1등 명단" : "상대 풀 절반씩 줄이기"} <span class="tag ${h.on ? "on" : "off"}">${state}</span>` +
      (fixed ? "" : `<span class="tag" title="단계 = 절반 줄인 횟수">단계 ${h.stage}</span>`) + `</h3>` +
      (fixed
        ? `<div class="sub">정책망 가중치 코사인 유사도 98 % 이상 = 한 무리, 무리마다 1등 (스위스 · 라운드로빈 순위, 그 뒤 모델은 메인이 못 이기는 쪽) 만 앉힘 · ` +
          `줄이지 않음 · 고정 상대 (팀6 · v2 · v3 등) 는 늘 앉음` +
          (ro ? ` · 명단 ${esc(ro.file || "")} (이터 ${(ro.it || 0).toLocaleString()}, ${(ro.n || 0).toLocaleString()} 명${ro.missing ? ` · 풀에 없음 ${ro.missing}` : ""})` : "") + `</div>`
        : `<div class="sub">처음엔 상대를 전부 넣고 · ${h.k} 번 판정 (75 이터마다) 동안 점수율 평균이 ${(100 * h.eps).toFixed(0)}%p 도 안 오르면 ` +
          `메인이 잘 이기는 절반을 뺌 · 최소 ${h.min} 명 · 고정 상대 (팀6 · v2 · v3 등) 는 늘 앉음</div>`) +
      `<div class="big">${h.n.toLocaleString()} 명 <small>${start ? `/ 처음 ${start.n.toLocaleString()} 명 · ` : ""}점수율 평균 ${pc(h.score)} · ` +
      `잰 상대 ${h.measured.toLocaleString()} / ${h.n.toLocaleString()} (${h.min_games} 판 이상)</small></div>` +
      `<div class="sub">최근 상승 ${gainOk ? pp(h.gain) : "-"} (기준 ${pp(h.eps)}) · 판정 ${hs.length} 회` +
      (h.checks_left ? ` · 수렴 판정까지 최소 ${h.checks_left} 회 더` : "") +
      (h.measured < 0.8 * h.n ? ` · 상대 80 % 가 판수를 채워야 판정 시작` : "") +
      (h.start_it !== null && h.start_it !== undefined && h.it ? ` · 이 단계 ${(h.it - h.start_it).toLocaleString()} 이터째` : "") + `</div>` +
      spark +
      (logs ? `<div class="sub" style="margin-top:8px">줄인 기록</div><div class="sk-rows">${logs}</div>` : "") +
      ((h.hardest || []).length ? `<div class="sub" style="margin-top:8px">가장 어려운 상대 (메인 점수율 낮은 순)</div><div class="sk-rows">${rowsOf(h.hardest, h.score || 0.5)}</div>` : "") +
      ((h.easiest || []).length ? `<div class="sub" style="margin-top:8px">가장 쉬운 상대 (다음에 빠질 쪽)</div><div class="sk-rows">${rowsOf(h.easiest, h.score || 0.5)}</div>` : "") +
      ((h.families || []).length ? `<div class="sk-chips">${h.families.map(([f, c]) => `<span>${esc(f)} ${c}</span>`).join("")}</div>` : "") +
      ((h.roster_all || []).length ? (() => {
        // 앉은 라이벌 전부의 전적 (12-01) -- 메인 점수율 낮은 (어려운) 순.  승 · 동시 · 시간초과 · 패는 리그 창 판수
        const R = h.roster_all, pct = (a, n) => n ? `${(100 * a / n).toFixed(0)}%` : "-";
        const rank = r => r.rr ? `라운드로빈 ${r.rr}위` : (r.swiss ? `스위스 ${r.swiss.toLocaleString()}위` : (r.basis ? esc(r.basis) : "-"));
        const body = R.map((r, i) => {
          const w = r.wdtl || [], n = r.n || 0, s = w.length ? w[0] + w[1] + w[2] + w[3] : 0;
          return `<tr><td class="num">${i + 1}</td><td title="${esc(r.name)}">${nm(r.name)}${r.pin ? ` <small class="dim">고정</small>` : ""}</td>` +
            `<td class="num">${n.toLocaleString()}</td><td class="num">${pc(r.rate)}</td>` +
            `<td class="num">${pct(w[0], s)}</td><td class="num">${pct(w[1], s)}</td><td class="num">${pct(w[2], s)}</td><td class="num">${pct(w[3], s)}</td>` +
            `<td>${rank(r)}</td><td class="num">${r.group ? r.group.toLocaleString() : "-"}</td></tr>`;
        }).join("");
        return `<details style="margin-top:8px"><summary>앉은 상대 전부 전적 (${R.length.toLocaleString()} 명, 메인 점수율 낮은 순)</summary>` +
          `<div style="max-height:520px;overflow:auto"><table class="tbl"><thead><tr><th>#</th><th>상대</th><th>판</th><th>메인 점수율</th>` +
          `<th>메인 승</th><th>동시</th><th>시간초과</th><th>메인 패</th><th>무리 1등 근거 (11-28 순위)</th><th>무리 크기</th></tr></thead>` +
          `<tbody>${body}</tbody></table></div></details>`;
      })() : "") +
      `</div>`);
  }
  // 퀵스타터
  if (d.qs) {
    const q = d.qs, left = q.rows.length, done = q.graduated.length, tot = left + done;
    const rows = q.rows.map(r => `<div class="sk-row" title="${esc(r.name)} · 최근 ${(r.n || 0).toLocaleString()} 판">` +
      `<span class="nm">${nm(r.name)}</span>${bar(r.rate, q.threshold, (r.rate || 0) >= q.threshold)}<span class="pct">${pc(r.rate)}</span></div>`).join("");
    cards.push(`<div class="skill"><h3>퀵스타터 <span class="tag ${left ? "on" : "off"}">${left ? "켜짐" : "끝"}</span>` +
      `<span class="tag" title="이 실행에서 퀵스타터를 켠 횟수">${d.qs_uses || 1} 회 사용</span></h3>` +
      `<div class="sub">검증 모델을 잠깐 학습 상대로 · 최근 ${q.min_n.toLocaleString()} 판 승률 ${100 * q.threshold}% 넘자마자 사라짐 (1 분마다 확인) · 검증은 그대로</div>` +
      `<div class="big">${done} <small>/ ${tot} 졸업 · 남은 ${left}</small></div>` +
      `<div class="sk-rows">${rows}</div>` +
      (done ? `<div class="sk-chips">${q.graduated.map(t => `<span>✓ ${nm(t)}</span>`).join("")}</div>` : "") + `</div>`);
  }
  // 고정 상대 졸업
  if (d.fixed && d.fixed.length) {
    const rows = d.fixed.map(r => {
      const dots = Array.from({length: r.need}, (_, i) => `<i class="${i < r.streak ? "on" : ""}"></i>`).join("");
      return `<div class="sk-row" title="최근 ${(r.n || 0).toLocaleString()} 판 · 연속 ${r.streak} / ${r.need}">` +
        `<span class="nm">${esc(r.name)} <span class="sk-dots">${dots}</span></span>${bar(r.rate, 1.0, (r.rate || 0) >= r.threshold)}<span class="pct">${pc(r.rate)}</span></div>`;
    }).join("");
    cards.push(`<div class="skill"><h3>고정 상대 졸업 <span class="tag on">감시 중</span></h3>` +
      `<div class="sub">최근 2 만 판 100.0 % 가 10 번 연속 (10 분 간격) 이면 학습에서 빠져 재검증으로 · 점 = 연속 횟수</div>` +
      `<div class="sk-rows">${rows}</div></div>`);
  }
  // 흡수 (킥스타팅) · 약한 흡수 -- 시작 λ 가 0.8 미만이거나 100 이터 이하면 "약한" 으로 친다 (11-26 사용자)
  {
    const weak = h => (h.start_coef ?? h.coef ?? 1) < 0.8 || (h.iters ?? 400) <= 100;
    const a = d.absorb, on = a && (a.coef || 0) > 0;
    const hist = d.absorb_hist || [];
    const sname = h => { const c = h.start_coef ?? h.coef, n = h.iters; return `${n ?? "-"} 이터 · λ ${c ?? "-"}`; };
    const row = h => {
      const why = {"일정": "일정 끝", "고도": "고도 도달", "승률": "승률 50%"}[h.why] || esc(h.why || "-");
      const alt = (h.alt_before && h.alt_after) ? ` · 고도 ${Math.round(h.alt_before).toLocaleString()} → ${Math.round(h.alt_after).toLocaleString()} ft` : "";
      return `<div class="sk-done" title="${esc(h.teacher || "")}"><b>✓ ${esc(h.name)}</b> <span>${sname(h)} · 이터 ${h.start_it.toLocaleString()} → ${h.ended_it.toLocaleString()} · ${why}` +
        ` · 일치 ${h.agree === null || h.agree === undefined ? "-" : (100 * h.agree).toFixed(0) + "%"} · KL ${h.kl === null || h.kl === undefined ? "-" : (+h.kl).toFixed(2)}${alt}</span></div>`;
    };
    for (const [title, isWeak, sub, hint] of [
      ["흡수 (킥스타팅)", false, "선생 행동을 학습 초반에만 따라 배움 · 세기 λ 1 → 0 (400 이터) · 선생 수준 고도에 닿으면 일찍 끝", `켜려면 "흡수 켜, 선생 OO"`],
      ["약한 흡수", true, "약한 전술 하나만 부드럽게 보강 · λ 0.5 → 0 (100 이터) · 살짝은 10 이터", `켜려면 "정면전 약한 흡수" 처럼 (전술 이름 + 약한/살짝)`]]) {
      const mine = hist.filter(h => weak(h) === isWeak);
      const cur = on && weak(a) === isWeak;
      cards.push(`<div class="skill"><h3>${title} <span class="tag ${cur ? "on" : "off"}">${cur ? "흡수 중" : "대기"}</span>` +
        `<span class="tag" title="이 실행에서 켠 횟수">${mine.length + (cur ? 1 : 0)} 회 사용</span></h3><div class="sub">${sub}</div>` +
        (cur ? `<div class="big">λ ${(a.coef ?? 0).toFixed(3)} <small>· ${esc(a.name || "")} → Main · KL ${a.kl === null || a.kl === undefined ? "-" : (+a.kl).toFixed(3)}` +
               ` · 일치 ${a.agree === null || a.agree === undefined ? "-" : (100 * a.agree).toFixed(0) + "%"} · 이터 ${a.it ?? "-"}</small></div>${bar((a.coef || 0) / (a.start_coef || 1), 0, false)}`
             : `<div class="big"><small>${hint}</small></div>`) +
        (mine.length ? `<div class="sub" style="margin-top:8px">완료 (${mine.length})</div><div class="sk-rows">${mine.slice().reverse().map(row).join("")}</div>` : "") +
        `</div>`);
    }
  }
  // 엔트로피
  if (d.entropy && d.entropy.main !== null && d.entropy.main !== undefined) {
    const e = d.entropy, mx = e.max || Math.log(27), r = e.main / mx;
    cards.push(`<div class="skill"><h3>탐색 (엔트로피) <span class="tag ${r < 0.25 ? "off" : "on"}">${r < 0.25 ? "붕괴 주의" : "정상"}</span></h3>` +
      `<div class="sub">출력 (${esc(e.desc || "27 칸")}) 확률이 얼마나 퍼졌나 · Main 목표 ${e.target ?? "-"} · 노란 선 = 경고선 25 %</div>` +
      `<div class="big">${e.main.toFixed(2)} <small>/ 최대 ${mx.toFixed(2)} (${(100 * r).toFixed(0)} %) · 계수 ${(+e.coef).toExponential(1)}</small></div>${bar(r, 0.25, r >= 0.25)}</div>`);
  }
  document.getElementById("skill-grid").innerHTML = cards.join("");
  document.getElementById("skill-note").textContent = d.log && d.log.length ? `최근 졸업: ${d.log[d.log.length - 1]}` : "";
  panel.hidden = !cards.length;
}
setTimeout(pollSkills, 3000);

setInterval(() => { if (!document.hidden) pollSkills(); }, 60000);


// ---------------------------------------------------------------------------
// 보상 설정 패널 (12-03 사용자 "현재 리워드 설정 요약표"): 이 실행이 쓰는 reward.yaml + 플러그인 결과 · 모양 항.  /api/reward
// ---------------------------------------------------------------------------
async function pollReward() {
  const panel = document.getElementById("reward-panel");
  const run = S.run || (S.runs.find(r => !r.kind) || {}).name;
  if (!panel || !run || /-exploiter-/.test(run)) { if (panel) panel.hidden = true; return; }
  let d;
  try { d = await get(`/api/reward?run=${encodeURIComponent(run)}`); } catch (e) { panel.hidden = true; return; }
  if (!d || !d.ok) { panel.hidden = true; return; }
  const esc = x => String(x).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
  const f = d.files || {};
  document.getElementById("reward-note").textContent = `${(f.plugin || "").split("/").slice(-2).join("/")} · 수정 ${f.plugin_mtime || "?"}`;
  const rows = (d.rows || []).map(r => `<tr><td class="dim">${esc(r[0])}</td><td>${esc(r[1])}</td><td class="num rw-v">${esc(r[2])}</td><td class="dim">${esc(r[3])}</td></tr>`).join("");
  const off = (d.off || []).map(r => `<span class="tag off" title="${esc(r[0])} = 0">${esc(r[1])}</span>`).join(" ");
  const on = (d.on || []).map(r => `<span class="tag on" title="${esc(r[0])}">${esc(r[1])} ${r[2]}</span>`).join(" ");
  const w = Object.entries(d.weights || {}).map(([k, v]) => `${esc(k)} ${v}`).join(" · ");
  const consts = Object.entries(d.consts || {}).map(([k, v]) => `${esc(k)}=${v}`).join("  ");
  document.getElementById("reward-body").innerHTML =
    (d.note ? `<div class="sub">${esc(d.note)}</div>` : "") +
    `<table class="rw-table"><thead><tr><th>언제</th><th>항목</th><th>보상</th><th>계산</th></tr></thead><tbody>${rows}</tbody></table>` +
    `<div class="sub">켜진 모양 항: ${on || "없음"}</div>` +
    `<div class="sub">꺼진 모양 항 (0): ${off || "없음"}</div>` +
    (d.rules ? `<div class="sub">규칙: ${esc(d.rules)}</div>` : "") +
    `<details class="sub"><summary>파일 · 가중치 · 상수 전부</summary>` +
    `<div>reward.yaml ${esc(f.reward_yaml || "")} -- ${w}</div><div>플러그인 ${esc(f.plugin || "")}</div><div class="mono">${consts}</div>` +
    `<div class="dim">학습 로그 ${esc(f.log || "")} 의 "보상 플러그인" 줄에서 찾은 파일 (그 학습이 실제로 쓰는 것)</div></details>`;
  panel.hidden = false;
}
setTimeout(pollReward, 3500);
setInterval(() => { if (!document.hidden) pollReward(); }, 120000);

// ---------------------------------------------------------------------------
// 관측 설정 패널 (12-03 사용자 "관측 항도 요약해서 표시"): 관측 판 칸 묶음 · 정책망에서 가린 칸 · 가치망 특권 칸.  /api/obs
// ---------------------------------------------------------------------------
async function pollObs() {
  const panel = document.getElementById("obs-panel");
  const run = S.run || (S.runs.find(r => !r.kind) || {}).name;
  if (!panel || !run || /-exploiter-/.test(run)) { if (panel) panel.hidden = true; return; }
  let d, ko = {};
  try { d = await get(`/api/obs?run=${encodeURIComponent(run)}`); } catch (e) { panel.hidden = true; return; }
  if (!d || !d.ok) { panel.hidden = true; return; }
  try { ko = (await import("/obs_ko.js")).OBS_KO || {}; } catch (e) { ko = {}; }
  const esc = x => String(x).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
  const drops = (d.drop || []).map(x => `${x.i} ${x.n}`).join(", ");
  document.getElementById("obs-note").textContent =
    `판 ${d.version} · 정책 입력 ${d.total} 칸${d.frame_stack > 1 ? ` (x${d.frame_stack} 프레임)` : ""}` +
    `${(d.drop || []).length ? ` · 가림 ${d.drop.length}` : ""} · 가치망 특권 ${(d.priv || []).length} 칸`;
  const chip = c => `<span class="obs-chip${c.drop ? " drop" : ""}" title="${esc(c.i)} ${esc(c.n)}${ko[c.n] ? " -- " + esc(ko[c.n]) : ""}${c.drop ? " (정책망에서 가림)" : ""}">${esc(c.n)}</span>`;
  const rows = (d.rows || []).map(r => `<tr><td>${esc(r.group)}</td><td class="num">${r.lo} ~ ${r.hi}</td><td class="num">${r.n}${r.dropped ? ` <small class="dim">(가림 ${r.dropped})</small>` : ""}</td>` +
    `<td>${r.cells.map(chip).join(" ")}</td></tr>`).join("");
  const priv = (d.priv || []).map(n => `<span class="obs-chip priv" title="${esc(n)} -- 학습 엔진 참값, 가치망만 본다 (CPU 채점에서는 0)">${esc(n)}</span>`).join(" ");
  document.getElementById("obs-body").innerHTML =
    (d.match ? "" : `<div class="sub warn">run.json 의 관측 칸 수 (${esc(d.obs_dim)}) 와 이름표 (${d.total}) 가 다르다</div>`) +
    `<table class="rw-table obs-table"><thead><tr><th>묶음</th><th>칸</th><th>수</th><th>칸 이름 (마우스를 올리면 설명)</th></tr></thead><tbody>${rows}</tbody></table>` +
    ((d.drop || []).length ? `<div class="sub">정책망에서 가린 칸: ${esc(drops)}${d.drop_why ? ` -- ${esc(d.drop_why)}` : ""}</div>` : `<div class="sub">정책망에서 가린 칸: 없음</div>`) +
    (priv ? `<div class="sub">가치망만 보는 특권 칸 (${(d.priv || []).length}): ${priv}</div>` : "") +
    `<div class="sub dim">${esc(d.policy || "")}</div>`;
  panel.hidden = false;
}
setTimeout(pollObs, 4000);
setInterval(() => { if (!document.hidden) pollObs(); }, 300000);
