// 실험 탭 (12-01) -- 모델 둘을 골라 고정 지도에 놓고 시작하면 한 판을 실시간으로 본다 (판마다 서버가 기록: sim_lab/0012.json · .npz).
//
// 위: 빨강 · 파랑 -- 이름 단추를 누르면 그쪽이 "놓을 쪽", 옆 목록이 모델.
// 지도 (고정, 가운데 기준 20 km): 누르면 놓을 쪽을 그 자리에 놓고, 누른 채 움직이면 기수가 손가락 쪽으로 (5 도 단위).
//   기체를 누르면 그쪽을 골라 끌어 옮기기, 기수 앞 점을 끌면 기수만.  재생 중에는 두 기체가 다 보이게 화면이 따라간다.
const $ = id => document.getElementById(id);
const SIDES = ["red", "blue"];
const COL = { red: "#f87171", blue: "#60a5fa" };
const WEZ_R = 1500, WEZ_DEG = 30, DT = 0.05;   // 사격 구역 리드각 반각 -- GPU 시뮬 `gpu/combat.py` WEZ_CONE_DEG · 교수님 환경 wez_cone_deg 와 같다
const HALF = 5000;                              // 배치 지도 반폭 [m] -- 가로 10 km (12-01 사용자 "거리가 너무 멀어")
const LS = "sim.v2";
// 대회 한 대진 다섯 출발 (12-02 사용자 "스폰별 배치 딸깍") -- `templates/project_wvr/config.yaml` scenarios, [x, y, 기수, kt] x (빨강, 파랑).
// 빨강 = 우리 (교수님 red), 바꿈 = 두 출발만 맞바꿈.  off = match.py 첫 대진 (seed0 1,000,000, 배치 j 의 씨앗 1,000,000 + j) 의 흔들림 그대로
// (`arena.initial` 로 뽑은 값 -- 예선 공식 출발).  정면은 흔들림이 없다.
const ARENA = {
  abeam: { nom: [[-5000, 0, 0, 450], [5000, 0, 180, 450]], off: [[-5000, 0, 3.75, 441.96], [5000, 0, 189.85, 441.96]] },
  chase: { nom: [[-1000, 0, 90, 450], [1000, 0, 90, 450]], off: [[-1000, 0, 84.42, 435.62], [1000, 0, 93.01, 435.62]] },
  headon: { nom: [[-5000, 0, 90, 450], [5000, 0, 270, 450]], off: null },
};
const SPAWNS = {
  abeam: { base: "abeam", swap: false, ko: "나란히" },
  abeam_sw: { base: "abeam", swap: true, ko: "나란히 바꿈" },
  chase: { base: "chase", swap: false, ko: "추격 · 쫓음" },
  chase_sw: { base: "chase", swap: true, ko: "추격 · 쫓김" },
  headon: { base: "headon", swap: false, ko: "정면" },
};
function spawnVals(key, official) {
  const sp = SPAWNS[key], a = ARENA[sp.base], src = (official && a.off) || a.nom;
  return sp.swap ? [src[1], src[0]] : src;
}

const st = {
  inited: false,
  models: [],
  spawn: {
    red: { x: -2500, y: 0, hdg: 0, kt: 450, health: 1, spec: "", label: "" },
    blue: { x: 2500, y: 0, hdg: 180, kt: 450, health: 1, spec: "bt3", label: "bt3 (규칙 봇)" },
  },
  active: "red",                               // 놓을 쪽
  view: { cx: 0, cy: 0, scale: 0.02 },
  mode: "edit",                                // edit | play
  rec: null, t: 0, playing: false, speed: 4, last: 0,          // 12-02 사용자: 재생 기본 4 배
  live: false,                                 // 일꾼이 아직 프레임을 보내는 중 (실시간)
  grid: null,                                  // 지금 보는 격자 기록 메타 (칸을 누르면 그 판)
  drag: null, busy: false,
};

export function open() {
  if (!st.inited) init();
  else reloadModels();                           // 탭을 다시 열 때마다 최신 스냅샷 목록 (12-02 사용자 "최신 이터가 안 뜬다")
  if (!_modelsTimer) _modelsTimer = setInterval(() => { if (document.getElementById("panel-sim")?.classList.contains("on")) reloadModels(); }, 120000);
  resize();
  draw();
}

let _modelsTimer = null;
function reloadModels() {
  // 모델 목록 새로 받기 -- 학습이 스냅샷을 계속 내므로 열려 있는 동안 2 분마다도.  고르는 중 (목록이 열림) 이면 건너뛴다
  if (SIDES.some(s => document.activeElement === document.querySelector(`.sim-m[data-side=${s}]`))) return;
  fetch("/api/sim_models").then(r => r.json()).then(d => {
    st.models = d.models || [];
    // "최신" (last.zip) 을 고른 쪽은 이름표도 새 이터로
    SIDES.forEach(s => {
      const m = st.models.find(x => x.spec === st.spawn[s].spec && !x.fav);
      if (m) st.spawn[s].label = m.label;
      fillModels(s);
    });
  }).catch(() => {});
}

// ----------------------------------------------------------------------------- 초기화

function init() {
  st.inited = true;
  try {
    const s = JSON.parse(localStorage.getItem(LS) || "null");
    if (s && s.spawn) Object.assign(st.spawn.red, s.spawn.red), Object.assign(st.spawn.blue, s.spawn.blue);
    if (s && s.engine) $("sim-engine").value = s.engine;
    if (s && s.active) st.active = s.active;
    if (s && s.spOff) $("sim-sp-off").checked = true;
  } catch (e) { /* 처음 */ }
  for (const b of document.querySelectorAll(".sim-spawns button[data-sp]")) b.onclick = () => placeSpawn(b.dataset.sp);
  $("sim-sp-off").onchange = () => {
    const k = spawnNow();                       // 지금 다섯 출발 중 하나에 놓여 있으면 그 출발을 새 설정으로 다시 놓는다
    if (k) placeSpawn(k); else save();
  };
  $("sim-name").addEventListener("input", () => { $("sim-name").dataset.auto = ""; });
  for (const b of document.querySelectorAll(".sim-fav")) b.onclick = () => toggleFav(b.dataset.side);
  fetch("/api/sim_models").then(r => r.json()).then(d => {
    st.models = d.models || [];
    if (!st.spawn.red.spec && st.models.length) {
      st.spawn.red.spec = st.models[0].spec;
      st.spawn.red.label = st.models[0].label;
    }
    SIDES.forEach(s => fillModels(s));
  });
  SIDES.forEach(s => {
    document.querySelector(`.sim-q[data-side=${s}]`).oninput = () => fillModels(s);
    const sel = document.querySelector(`.sim-m[data-side=${s}]`);
    sel.onchange = () => {
      const m = st.models.find(x => x.spec === sel.value);
      st.spawn[s].spec = sel.value;
      st.spawn[s].label = m ? m.label : sel.value;
      setActive(s);
      save(); sideText();
    };
    document.querySelector(`.sim-put-btn[data-side=${s}]`).onclick = () => setActive(s);
    for (const k of ["kt", "health", "x", "y", "hdg"]) {
      const el = document.querySelector(`.sim-${k}[data-side=${s}]`);
      el.onchange = () => { st.spawn[s][k] = +el.value; save(); draw(); };
    }
  });
  setActive(st.active);
  $("sim-start").onclick = start;
  $("sim-g-start").onclick = startGrid;
  $("sim-g-arena").onclick = startArena;
  $("sim-g-polar").onclick = startPolar;
  $("sim-grid-fork").onclick = startFork;
  for (const el of document.querySelectorAll(".sim-gridcfg input")) el.addEventListener("input", () => { gridCount(); draw(); });
  gridCount();
  $("sim-engine").onchange = save;
  $("sim-edit").onclick = () => {
    st.mode = "edit"; st.playing = false;
    $("sim-play").textContent = "재생";
    draw();
  };
  $("sim-play").onclick = () => {
    if (!st.rec || !st.rec.frames.t.length) return;
    st.mode = "play";
    if (st.t >= (st.rec.frames.t.length - 1) * DT && !st.live) st.t = 0;
    st.playing = !st.playing; st.last = performance.now();
    $("sim-play").textContent = st.playing ? "멈춤" : "재생";
    if (st.playing) requestAnimationFrame(tick);
    draw();
  };
  $("sim-speed").onchange = e => { st.speed = +e.target.value; };
  $("sim-time").oninput = e => {
    if (!st.rec) return;
    st.mode = "play";
    st.t = +e.target.value * Math.max(0, st.rec.frames.t.length - 1) * DT;
    draw();
  };
  // 폰: 설정 · 기록 창
  $("sim-open-setup").onclick = () => sheet("setup");
  $("sim-open-rec").onclick = () => sheet("records");
  $("sim-close").onclick = () => sheet(null);
  $("sim-status").onclick = () => { if (st.rec && st.rec.meta.report && window.innerWidth <= 900) sheet("records"); };
  const cv = $("sim-map");
  cv.addEventListener("pointerdown", down);
  cv.addEventListener("pointermove", move);
  cv.addEventListener("pointerup", up);
  cv.addEventListener("pointercancel", up);
  cv.addEventListener("wheel", wheel, { passive: false });
  cv.addEventListener("contextmenu", e => e.preventDefault());
  const ac = $("sim-alt");
  const seek = e => {
    if (!st.rec || !st.rec.frames.t.length) return;
    const r = ac.getBoundingClientRect();
    const f = Math.min(1, Math.max(0, (e.clientX - r.left - 48) / (r.width - 56)));
    st.mode = "play";
    st.t = f * (st.rec.frames.t.length - 1) * DT;
    draw();
  };
  ac.addEventListener("pointerdown", e => { seek(e); ac.setPointerCapture(e.pointerId); ac._d = true; });
  ac.addEventListener("pointermove", e => { if (ac._d) seek(e); });
  ac.addEventListener("pointerup", () => { ac._d = false; });
  window.addEventListener("resize", () => { if (st.inited) { resize(); draw(); } });
  loadList();
}

function save() {
  localStorage.setItem(LS, JSON.stringify({ spawn: st.spawn, engine: $("sim-engine").value, active: st.active, spOff: $("sim-sp-off").checked }));
}

const isFav = spec => st.models.some(m => m.fav && m.spec === spec);

async function toggleFav(s) {
  // 고른 모델을 즐겨찾기 (모델 목록 맨 위 "★ 즐겨찾기") 에 넣기 · 빼기 -- 서버 파일이라 폰 · PC 가 같이 본다
  const p = st.spawn[s];
  if (!p.spec || st.favBusy) return;              // 앞 요청이 끝나기 전에 또 누르면 무시 (두 번 "넣기" 가 되지 않게)
  st.favBusy = true;
  try {
    const on = !isFav(p.spec);
    const label = (st.models.find(m => m.spec === p.spec && !m.fav) || {}).label || p.label || p.spec;
    await fetch("/api/sim_fav", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ spec: p.spec, label, on }) });
    const d = await fetch("/api/sim_models").then(r => r.json()).catch(() => null);
    if (d) st.models = d.models || [];
    SIDES.forEach(x => fillModels(x));
  } finally {
    st.favBusy = false;
  }
}

function placeSpawn(key) {
  // 대회 출발 단추 -- 두 기체를 그 출발에 (체력 1).  이름 칸이 비었거나 전에 단추가 채운 것이면 출발 이름으로
  const v = spawnVals(key, $("sim-sp-off").checked);
  SIDES.forEach((s, i) => Object.assign(st.spawn[s], { x: v[i][0], y: v[i][1], hdg: v[i][2], kt: v[i][3], health: 1 }));
  const nm = $("sim-name");
  if (!nm.value.trim() || nm.dataset.auto === "1") {
    nm.value = SPAWNS[key].ko + ($("sim-sp-off").checked && ARENA[SPAWNS[key].base].off ? " (공식)" : "");
    nm.dataset.auto = "1";
  }
  st.mode = "edit"; st.playing = false;
  $("sim-play").textContent = "재생";
  save(); draw();
}

function spawnNow() {
  // 지금 배치가 다섯 출발 (흔들림 없음 · 공식) 중 어느 것인가 -- 단추 불 켜기
  const same = (p, q) => Math.abs(p.x - q[0]) < 1 && Math.abs(p.y - q[1]) < 1 && Math.abs(norm(p.hdg - q[2])) < 0.01 && Math.abs(p.kt - q[3]) < 0.01;
  for (const k of Object.keys(SPAWNS)) {
    for (const off of [false, true]) {
      const v = spawnVals(k, off);
      if (same(st.spawn.red, v[0]) && same(st.spawn.blue, v[1])) return k;
    }
  }
  return null;
}

function setActive(s) {
  st.active = s;
  document.querySelectorAll(".sim-pk").forEach(el => el.classList.toggle("on", el.dataset.side === s));
  save();
  draw();
}

function sheet(which) {
  const el = $("sim-side");
  if (!which) { el.classList.remove("open"); return; }
  el.dataset.show = which;
  $("sim-sheet-title").textContent = which === "records" ? "리포트 · 실험 기록" : "설정";
  el.classList.add("open");
  if (which === "records") loadList();
}

function fillModels(s) {
  const q = document.querySelector(`.sim-q[data-side=${s}]`).value.trim().toLowerCase();
  const sel = document.querySelector(`.sim-m[data-side=${s}]`);
  sel.innerHTML = "";
  let grp = null, og = null, found = false;
  for (const m of st.models) {
    const hitq = !q || m.label.toLowerCase().includes(q) || m.group.toLowerCase().includes(q);
    if (!hitq && m.spec !== st.spawn[s].spec) continue;     // 지금 고른 모델은 거를 때도 남긴다
    if (m.group !== grp) {
      grp = m.group;
      og = document.createElement("optgroup");
      og.label = grp;
      sel.appendChild(og);
    }
    const o = document.createElement("option");
    o.value = m.spec;
    o.textContent = m.label;
    if (m.spec === st.spawn[s].spec && !found) { o.selected = true; found = true; }   // 즐겨찾기와 원래 묶음에 둘 다 있으면 위의 것
    og.appendChild(o);
  }
  if (!found && st.spawn[s].spec) {               // 목록에 없는 모델 (옛 기록) -- 그대로 보여 준다
    const o = document.createElement("option");
    o.value = st.spawn[s].spec;
    o.textContent = st.spawn[s].label || st.spawn[s].spec;
    o.selected = true;
    sel.prepend(o);
  }
  sideText();
}

// ----------------------------------------------------------------------------- 좌표

function resize() {
  for (const id of ["sim-map", "sim-alt"]) {
    const c = $(id), r = c.getBoundingClientRect(), d = window.devicePixelRatio || 1;
    c.width = Math.max(1, Math.round(r.width * d));
    c.height = Math.max(1, Math.round(r.height * d));
  }
}

function dims() {
  const c = $("sim-map"), d = window.devicePixelRatio || 1;
  return [c.width / d, c.height / d];
}

function w2s(x, y) {
  const [W, H] = dims();
  return [W / 2 + (x - st.view.cx) * st.view.scale, H / 2 - (y - st.view.cy) * st.view.scale];
}

function s2w(px, py) {
  const [W, H] = dims();
  return [st.view.cx + (px - W / 2) / st.view.scale, st.view.cy - (py - H / 2) / st.view.scale];
}

function editView() {
  // 고정 지도 -- 가운데 기준 20 km (짧은 변 기준).  화면 밖에 놓인 기체 (불러온 기록 · 숫자 입력) 가 있을 때만 거기까지 넓힌다
  const [W, H] = dims();
  let sc = Math.min(W, H) / (2 * HALF);
  for (const s of SIDES) {
    sc = Math.min(sc, (W / 2) / (Math.abs(st.spawn[s].x) + 800), (H / 2) / (Math.abs(st.spawn[s].y) + 800));
  }
  st.view.cx = 0; st.view.cy = 0;
  st.view.scale = sc;
}

const rad = d => d * Math.PI / 180;
const norm = d => ((d % 360) + 540) % 360 - 180;

function handlePos(s) {
  const p = st.spawn[s], [sx, sy] = w2s(p.x, p.y);
  return [sx + Math.sin(rad(p.hdg)) * 48, sy - Math.cos(rad(p.hdg)) * 48];
}

// ----------------------------------------------------------------------------- 누르기

function hit(px, py, touch) {
  const k = touch ? 1.8 : 1;
  for (const s of SIDES) {
    const [hx, hy] = handlePos(s);
    if (Math.hypot(px - hx, py - hy) < 12 * k) return { side: s, what: "rot" };
  }
  for (const s of SIDES) {
    const [sx, sy] = w2s(st.spawn[s].x, st.spawn[s].y);
    if (Math.hypot(px - sx, py - sy) < 16 * k) return { side: s, what: "move" };
  }
  return null;
}

function pos(e) {
  const r = $("sim-map").getBoundingClientRect();
  return [e.clientX - r.left, e.clientY - r.top];
}

function headTo(p, px, py, snap) {
  const [sx, sy] = w2s(p.x, p.y);
  let a = Math.atan2(px - sx, -(py - sy)) * 180 / Math.PI;
  a = Math.round(a / snap) * snap;
  p.hdg = (a + 360) % 360;
}

function down(e) {
  if (st.mode !== "edit") return;                 // 재생 중에는 지도를 안 건드린다 ("배치" 를 누르면 배치로)
  e.preventDefault();
  const [px, py] = pos(e);
  try { $("sim-map").setPointerCapture(e.pointerId); } catch (_) { /* 손을 뗀 뒤 온 이벤트 */ }
  const touch = e.pointerType === "touch";
  const h = hit(px, py, touch);
  if (h) {
    setActive(h.side);
    st.drag = { what: h.what, side: h.side, px, py, touch };
  } else {
    // 빈 곳 -- 놓을 쪽을 여기에 놓고, 누른 채 움직이면 기수
    const p = st.spawn[st.active];
    const [x, y] = s2w(px, py);
    p.x = Math.round(x / 10) * 10;
    p.y = Math.round(y / 10) * 10;
    st.drag = { what: "place", side: st.active, px, py, touch };
  }
  draw();
}

function move(e) {
  const [px, py] = pos(e);
  if (!st.drag) {
    if (st.mode === "edit" && e.pointerType === "mouse") $("sim-map").style.cursor = hit(px, py) ? "grab" : "crosshair";
    return;
  }
  const d = st.drag, p = st.spawn[d.side];
  if (d.what === "move") {
    const [x, y] = s2w(px, py);
    p.x = Math.round(x / 10) * 10;
    p.y = Math.round(y / 10) * 10;
  } else if (d.what === "rot" || (d.what === "place" && Math.hypot(px - d.px, py - d.py) > 12)) {
    headTo(p, px, py, e.shiftKey ? 15 : 5);
  }
  draw();
}

function up() {
  if (!st.drag) return;
  st.drag = null;
  save();
  draw();
}

function wheel(e) {
  // 기체 위 휠 = 기수 5 도씩 (지도 확대 · 옮기기는 없다 -- 고정 지도)
  e.preventDefault();
  if (st.mode !== "edit") return;
  const h = hit(...pos(e));
  if (!h) return;
  const p = st.spawn[h.side];
  p.hdg = ((p.hdg + (e.deltaY > 0 ? 5 : -5)) % 360 + 360) % 360;
  save();
  draw();
}

// ----------------------------------------------------------------------------- 시작 (실시간) · 기록

async function start() {
  if (st.busy) return;
  const sp = st.spawn;
  if (!sp.red.spec || !sp.blue.spec) { status("두 쪽 모델을 골라 주세요", true); return; }
  sheet(null);
  st.busy = true;
  $("sim-start").disabled = true;
  const eng = $("sim-engine").value;
  status(eng === "cpu" ? "시작 중... (처음 쓰는 모델은 제출 형식으로 내보내느라 10 초쯤)" : "계산 중... (GPU 는 끝까지 계산한 뒤 재생, 약 15 초)");
  try {
    const body = {
      red: { ...sp.red }, blue: { ...sp.blue },
      t_max: +$("sim-tmax").value || 120, seed: 0, name: $("sim-name").value.trim(), engine: eng,
    };
    const r = await fetch("/api/sim_run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const rd = r.body.getReader(), dec = new TextDecoder();
    let buf = "", end = null;
    for (;;) {
      const { value, done } = await rd.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, i).trim();
        buf = buf.slice(i + 1);
        if (!line) continue;
        const o = JSON.parse(line);
        if (o.type === "start") liveStart(o.meta);
        else if (o.type === "frames") liveFrames(o.k0, o.frames);
        else if (o.type === "done" || o.type === "error") end = o;
      }
    }
    if (!end) throw new Error("연결이 끊겼어요");
    if (end.type === "error") throw new Error(end.error || "실패");
    st.live = false;
    st.rec.meta = end.meta;
    // 결과는 재생이 끝날 때 보인다 (미리 알려 주지 않게) -- `tick` 이 끝에서 `reveal`
    if (st.playing) status(`#${end.meta.no} 로 저장 · 재생 중`);
    else reveal();
    draw();
  } catch (e) {
    st.live = false;
    status(`오류: ${e.message}`, true);
  } finally {
    st.busy = false;
    $("sim-start").disabled = false;
  }
}

function gridCfg() {
  return {
    half: Math.max(500, (+$("sim-g-half").value || 5) * 1000),
    step: Math.max(250, (+$("sim-g-step").value || 1) * 1000),
    hstep: Math.max(15, +$("sim-g-hstep").value || 45),
    swap: $("sim-g-swap").checked,
    reps: Math.max(1, Math.min(8, Math.round(+$("sim-g-reps").value || 1))),
    team6: $("sim-g-team6").checked,
  };
}

function gridCount() {
  const g = gridCfg(), N = Math.round(g.half / g.step);
  let pts = 0;
  for (let i = -N; i <= N; i++) for (let k = -N; k <= N; k++) if (Math.hypot(i * g.step, k * g.step) >= 300) pts++;
  const nd = Math.max(1, Math.round(360 / g.hstep)), n = pts * nd * (g.swap ? 2 : 1) * g.reps, nf = g.team6 ? 6 : 1;
  const sec = nf * (30 + n / 600 * 40 + n * 0.03);
  $("sim-g-count").textContent = `${2 * N + 1} x ${2 * N + 1} 자리 · ${nd} 방향${g.reps > 1 ? ` · 반복 ${g.reps}` : ""} · ${n.toLocaleString()} 판${nf > 1 ? ` x 상대 ${nf}` : ""}`
    + ` (약 ${sec < 90 ? Math.round(sec) + " 초" : Math.round(sec / 60) + " 분"}, 기록 약 ${Math.round(n * nf * 0.13)} MB)${n > 6000 ? " -- 6,000 판 넘음" : ""}`;
}

async function startGrid() {
  const sp = st.spawn;
  if (!sp.red.spec || !sp.blue.spec) { status("두 쪽 모델을 골라 주세요", true); return; }
  const g = gridCfg();
  runBatch({
    kind: "grid", engine: "gpu", red: { ...sp.red }, blue: { ...sp.blue },
    center: { x: sp.red.x, y: sp.red.y, hdg: sp.red.hdg }, half: g.half, step: g.step, hstep: g.hstep, swap: g.swap, reps: g.reps,
    foes: g.team6 ? "team6" : undefined,
    t_max: +$("sim-tmax").value || 120, seed: 0, name: $("sim-name").value.trim(),
  }, "바둑판");
}

function startArena() {
  // 대회 출발 (12-01 밤 교수님 대회 한 대진 5 판: 나란히 · 나란히 바꿈 · 추격 · 추격 바꿈 · 정면, `match.py` 와 같은 씨앗 -- 첫 대진 = 대회 공식 출발) 판 여럿 -- 갈라 치기 재료
  const sp = st.spawn;
  if (!sp.red.spec || !sp.blue.spec) { status("두 쪽 모델을 골라 주세요", true); return; }
  const g = gridCfg();
  runBatch({
    kind: "grid", layout: "arena", engine: "gpu", red: { ...sp.red }, blue: { ...sp.blue },
    n_arena: Math.max(5, Math.min(6000, Math.round(+$("sim-g-narena").value || 250))), foes: g.team6 ? "team6" : undefined,
    t_max: +$("sim-tmax").value || 120, seed: 0, name: $("sim-name").value.trim(),
  }, "대회 출발");
}

function startPolar() {
  // 극좌표 바둑판 + 속도 띠 (우리 속도 느림 300~420 · 보통 420~540 · 빠름 540~650 kt, 파랑 450 kt) + 확인 단계 -- 검증 상대 6 개 체크면 상대마다
  const sp = st.spawn;
  if (!sp.red.spec || !sp.blue.spec) { status("두 쪽 모델을 골라 주세요", true); return; }
  const g = gridCfg();
  runBatch({
    kind: "grid", layout: "polar", engine: "gpu", red: { ...sp.red }, blue: { ...sp.blue, kt: 450 }, bstep: 30, hstep: 45, confirm: 120, confirm_reps: 3,
    foes: g.team6 ? "team6" : undefined, t_max: +$("sim-tmax").value || 120, seed: 0, name: $("sim-name").value.trim(),
  }, "극좌표 바둑판");
}

function startFork() {
  // 지금 보는 기록의 진 판들을 처음부터 그대로 다시 밟아 끝나기 5 · 10 · 20 초 전에서 놓아 준다 -- 놓기 직전 기수 명령 0 · +-1 · +-2 도 갈래
  if (!st.grid) return;
  runBatch({ kind: "fork", engine: "gpu", src: st.grid.no, backs: [5, 10, 20], perts: [0, -2, -1, 1, 2], max_src: 120, pick: "loss", seed: 0 },
           "갈라 치기");
}

async function runBatch(body, label) {
  if (st.busy) return;
  sheet(null);
  st.busy = true;
  const btns = ["sim-g-start", "sim-start", "sim-g-arena", "sim-g-polar", "sim-grid-fork"].map($).filter(Boolean);
  btns.forEach(x => { x.disabled = true; });
  status(`${label} 보내는 중... (처음 한 번은 GPU 준비로 30 초쯤 더)`);
  try {
    const r = await fetch("/api/sim_run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const rd = r.body.getReader(), dec = new TextDecoder();
    let buf = "", end = null;
    for (;;) {
      const { value, done } = await rd.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, i).trim();
        buf = buf.slice(i + 1);
        if (!line) continue;
        const o = JSON.parse(line);
        if (o.type === "progress") status(o.text);
        else if (o.type === "done" || o.type === "error") end = o;
      }
    }
    if (!end) throw new Error("연결이 끊겼어요");
    if (end.type === "error") throw new Error(end.error || "실패");
    st.gridSel = null;
    renderGrid(end.meta);
    const s = end.meta.summary;
    const bt = end.meta.batch ? ` · 상대 ${end.meta.batch.length} 개 기록 ${end.meta.batch.map(b => "#" + b.no).join(" ")} (기록 목록에서 상대별로)` : "";
    status(`#${end.meta.no} ${label} ${s.n} 판 -- 빨강 승 ${s.red_win} · 파랑 승 ${s.blue_win} · 무 ${s.draw} (GPU ${end.meta.sim_s} 초)${bt}`);
    loadList();
  } catch (e) {
    status(`오류: ${e.message}`, true);
  } finally {
    st.busy = false;
    btns.forEach(x => { x.disabled = false; });
  }
}

const RES_COL = { win: "#f87171", loss: "#60a5fa", draw: "#4b5563" };
const CODE_KO = {
  release: "공세 포기", noclose: "추격 실패", turnrate: "선회율 열세", bugout: "완전 이탈", extend: "이격", reversal: "체력 우위 역전",
  overshoot: "오버슈트", defensive: "방어 장기화", noshot: "사격 기회 미전환", altitude: "고도 띠 위험", headon: "정면 사격 교환",
  lufbery: "원 돌기 교착", noengage: "교전 없음", altcrit: "고도 실격선 근접", headon_loss: "정면 교환 손해",
  hit6: "6 시에서 맞음", snapshot: "옆 · 앞에서 맞음",
  brakedump: "고속 우위 포기", fastwide: "고속 과선회", lowenergy: "저속 피격 · 에너지 고갈", farorbit: "원거리 헛선회",
};
const SCORE = { win: 1, draw: 0.5, loss: 0 };

function scoreCol(v) {
  // 빨강 승 (1) 빨강 · 반반 (0.5) 회색 · 파랑 승 (0) 파랑
  const lerp = (a, b, t) => a.map((x, i) => Math.round(x + (b[i] - x) * t));
  const R = [248, 113, 113], G = [75, 85, 99], B = [96, 165, 250];
  const c = v >= 0.5 ? lerp(G, R, (v - 0.5) * 2) : lerp(B, G, v * 2);
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

function renderGrid(meta) {
  // 바둑판 결과 -- 자리마다 모든 방향 평균 점수 (빨강 기준 승 1 · 무 0.5 · 패 0), 칸 왼쪽 그대로 · 오른쪽 자리 바꿈.  자리를 누르면 방향들
  st.grid = meta;
  const box = $("sim-grid");
  box.hidden = false;
  const s = meta.summary;
  const lay = meta.layout || "board";
  $("sim-grid-title").textContent = `${LAYOUT_KO[lay] || lay} 결과 #${meta.no}${meta.name ? " · " + meta.name : ""}`;
  $("sim-grid-hint").textContent = LAYOUT_HINT[lay] || "";
  $("sim-grid-fork").hidden = lay === "fork";
  $("sim-grid-sum").innerHTML = `<span style="color:${COL.red}">빨강 ${esc(meta.red.label || meta.red.spec)}</span> 승 ${s.red_win} · `
    + `<span style="color:${COL.blue}">파랑 ${esc(meta.blue.label || meta.blue.spec)}</span> 승 ${s.blue_win} · 무 ${s.draw} / ${s.n} 판`
    + (lay !== "board" ? "" : ` · ${2 * meta.N + 1} x ${2 * meta.N + 1} 자리 (간격 ${meta.step / 1000} km) · 방향 ${meta.hstep} 도 간격${(meta.reps || 1) > 1 ? ` · 같은 출발 ${meta.reps} 번 (색 = 평균)` : ""}`);
  const top = Object.entries(s.codes || {}).sort((a, b) => b[1] - a[1]).slice(0, 8);
  $("sim-grid-codes").innerHTML = top.length ? `리포트 많이 나온 것 (뜬 판 수${s.codes_ev ? "" : " -- 옛 기록은 이벤트 수"}): ` + top.map(([k, v]) => {
    const [side, code] = k.split(":");
    const who = side === "both" ? "양쪽" : side === "red" ? `<span style="color:${COL.red}">빨강</span>` : `<span style="color:${COL.blue}">파랑</span>`;
    return `${who} ${CODE_KO[code] || code} ${v}`;
  }).join(" · ") : "";
  if (lay === "polar") { renderPolar(meta); return; }
  if (lay !== "board") { renderStrip(meta); return; }
  const N = meta.N, M = 2 * N + 1;
  const pos = {};
  for (const c of meta.cells) (pos[`${c.i}:${c.j}`] = pos[`${c.i}:${c.j}`] || []).push(c);
  const wrap = $("sim-grid-charts");
  wrap.innerHTML = "";
  const d = window.devicePixelRatio || 1;
  const Sz = Math.min(360, Math.max(220, wrap.clientWidth || 340));
  const cs = Sz / M;
  const cv = document.createElement("canvas");
  cv.width = Sz * d; cv.height = Sz * d; cv.style.width = Sz + "px"; cv.style.height = Sz + "px";
  const g = cv.getContext("2d");
  g.setTransform(d, 0, 0, d, 0, 0);
  g.fillStyle = "#0b0e12"; g.fillRect(0, 0, Sz, Sz);
  for (let jj = N; jj >= -N; jj--) {
    for (let ii = -N; ii <= N; ii++) {
      const x0 = (ii + N) * cs, y0 = (N - jj) * cs, list = pos[`${ii}:${jj}`];
      if (!list) continue;
      for (const sw of meta.swap ? [0, 1] : [0]) {
        const sub = list.filter(c => (c.swap ? 1 : 0) === sw);
        if (!sub.length) continue;
        const v = sub.reduce((a, c) => a + SCORE[c.result.red], 0) / sub.length;
        g.fillStyle = scoreCol(v);
        const w = meta.swap ? cs / 2 : cs;
        g.fillRect(x0 + sw * w + 0.5, y0 + 0.5, w - (meta.swap && sw === 0 ? 0 : 1), cs - 1);
      }
      if (st.gridSel && st.gridSel.i === ii && st.gridSel.j === jj) {
        g.strokeStyle = "#fde047"; g.lineWidth = 2; g.strokeRect(x0 + 1, y0 + 1, cs - 2, cs - 2);
      }
    }
  }
  // 바둑판 줄 + 가운데 빨강 (위 = 빨강 기수)
  g.strokeStyle = "rgba(0,0,0,.35)"; g.lineWidth = 1;
  for (let k = 0; k <= M; k++) { g.beginPath(); g.moveTo(k * cs, 0); g.lineTo(k * cs, Sz); g.stroke(); g.beginPath(); g.moveTo(0, k * cs); g.lineTo(Sz, k * cs); g.stroke(); }
  const cx = Sz / 2, cy = Sz / 2, r = Math.max(6, cs * 0.35);
  g.fillStyle = "#0b0e12"; g.fillRect(cx - cs / 2, cy - cs / 2, cs, cs);
  g.fillStyle = COL.red;
  g.beginPath(); g.moveTo(cx, cy - r); g.lineTo(cx + r * 0.7, cy + r * 0.8); g.lineTo(cx, cy + r * 0.35); g.lineTo(cx - r * 0.7, cy + r * 0.8); g.closePath(); g.fill();
  cv.onclick = e => {
    const rc = cv.getBoundingClientRect();
    const ii = Math.floor((e.clientX - rc.left) / cs) - N, jj = N - Math.floor((e.clientY - rc.top) / cs);
    if (!pos[`${ii}:${jj}`]) return;
    st.gridSel = { i: ii, j: jj };
    renderGrid(meta);
  };
  const leg = document.createElement("div");
  leg.className = "hint";
  leg.innerHTML = `<span style="color:#f87171">■ 빨강 승</span> · <span style="color:#9aa4b1">■ 반반 · 무</span> · <span style="color:#60a5fa">■ 파랑 승</span> · 위 = 빨강 기수 방향`;
  wrap.appendChild(cv);
  wrap.appendChild(leg);
  renderPos(meta, pos);
}

const SCEN_KO = { "abeam": "나란히", "abeam swapped": "나란히 · 자리 바꿈", "chase": "추격 · 빨강이 쫓음", "chase swapped": "추격 · 파랑이 쫓음", "head-on": "정면" };
const LAYOUT_KO = { board: "바둑판", arena: "대회 출발", fork: "갈라 치기", polar: "극좌표 바둑판" };
const LAYOUT_HINT = {
  board: "자리 색 = 모든 방향 평균 (빨강 승 ↔ 파랑 승) · 칸 왼쪽 그대로 · 오른쪽 자리 바꿈 · 누르면 그 자리 방향들",
  arena: "대회 한 대진 5 판 (나란히 · 나란히 바꿈 · 추격 · 추격 바꿈 · 정면, 첫 대진 = 대회 공식 출발) -- 칸 하나 = 판 하나, 누르면 그 판",
  polar: "빨강 가운데 (위 = 기수), 고리 = 거리 (안 0.4 km ~ 밖 5 km), 부채꼴 = 상대 방위 -- 색 = 1 단계 평균, 위 단추로 우리 속도 띠 고르기 · 누르면 그 자리 방향 x 속도",
  fork: "진 판을 처음부터 그대로 다시 밟아 끝나기 N 초 전에서 놓아 줌 -- 칸 = 놓기 직전 기수 명령 0 · -2 · -1 · +1 · +2 도 갈래, 누르면 그 판",
};

function renderPolar(meta) {
  // 극좌표 바둑판 + 속도 띠 -- 원판 (거리 고리 x 방위 부채꼴, 색 = 고른 속도 띠의 1 단계 평균), 누르면 그 자리 방향 x 속도 나침반
  const wrap = $("sim-grid-charts");
  wrap.innerHTML = "";
  const bands = meta.band_ko || ["느림", "보통", "빠름"], rngs = meta.ranges, bstep = meta.bstep;
  if (st.polarBand === undefined) st.polarBand = -1;
  const ps = (meta.summary || {}).polar || {};
  const bar = document.createElement("div");
  bar.className = "hint";
  [-1, ...bands.map((_, i) => i)].forEach(bi => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = bi < 0 ? "속도 전체" : `${bands[bi]} ${meta.bands[bi][0]}~${meta.bands[bi][1]} kt`;
    if (st.polarBand === bi) b.style.outline = "2px solid #fde047";
    b.onclick = () => { st.polarBand = bi; renderPolar(meta); };
    bar.appendChild(b);
  });
  wrap.appendChild(bar);
  const tab = document.createElement("div");
  tab.className = "hint";
  tab.innerHTML = bands.map((nm, i) => { const v = ps[String(i)]; return v ? `<b>${nm}</b> 승 ${Math.round(v.win * 100)} · 무 ${Math.round(v.draw * 100)} · 패 ${Math.round(v.loss * 100)} % (반복해도 지는 배치 ${v.robust_loss} / 확인 ${v.confirmed})` : ""; }).join("<br>");
  wrap.appendChild(tab);
  const by = {};
  for (const c of meta.cells) {
    if (c.stage !== 1 || (st.polarBand >= 0 && c.band !== st.polarBand)) continue;
    (by[`${c.rng}:${c.brg}`] = by[`${c.rng}:${c.brg}`] || []).push(c);
  }
  const d = window.devicePixelRatio || 1, Sz = Math.min(360, Math.max(240, wrap.clientWidth || 340)), cx = Sz / 2, cy = Sz / 2;
  const r0 = 14, rw = (Sz / 2 - 6 - r0) / rngs.length, sec = rad(bstep);
  const cv = document.createElement("canvas");
  cv.width = Sz * d; cv.height = Sz * d; cv.style.width = Sz + "px"; cv.style.height = Sz + "px";
  const g = cv.getContext("2d");
  g.setTransform(d, 0, 0, d, 0, 0);
  g.fillStyle = "#0b0e12"; g.fillRect(0, 0, Sz, Sz);
  rngs.forEach((rk, ri) => {
    for (let b = 0; b < 360; b += bstep) {
      const list = by[`${rk}:${b}`];
      if (!list) continue;
      const v = list.reduce((a, c) => a + SCORE[c.result.red], 0) / list.length;
      const a0 = rad(b) - Math.PI / 2 - sec / 2, a1 = a0 + sec, ri0 = r0 + ri * rw, ri1 = ri0 + rw;
      g.beginPath(); g.arc(cx, cy, ri1 - 0.5, a0 + 0.01, a1 - 0.01); g.arc(cx, cy, ri0 + 0.5, a1 - 0.01, a0 + 0.01, true); g.closePath();
      g.fillStyle = scoreCol(v); g.fill();
      if (st.gridSel && st.gridSel.rng === rk && st.gridSel.brg === b) { g.strokeStyle = "#fde047"; g.lineWidth = 2; g.stroke(); }
    }
  });
  g.fillStyle = "#94a3b8"; g.font = "9px Segoe UI, sans-serif";
  rngs.forEach((rk, ri) => { if (ri % 2 === 0 || ri === rngs.length - 1) g.fillText(`${rk}`, cx + 2, cy - (r0 + (ri + 1) * rw) + 9); });
  g.fillStyle = COL.red;
  g.beginPath(); g.moveTo(cx, cy - 9); g.lineTo(cx + 6, cy + 7); g.lineTo(cx, cy + 3); g.lineTo(cx - 6, cy + 7); g.closePath(); g.fill();
  cv.onclick = e => {
    const rc = cv.getBoundingClientRect();
    const x = e.clientX - rc.left - cx, y = e.clientY - rc.top - cy, rr = Math.hypot(x, y);
    const ri = Math.floor((rr - r0) / rw);
    if (ri < 0 || ri >= rngs.length) return;
    let ang = Math.atan2(x, -y); if (ang < 0) ang += 2 * Math.PI;
    const b = (Math.round(ang / sec) * bstep) % 360;
    st.gridSel = { rng: rngs[ri], brg: b };
    renderPolar(meta);
  };
  wrap.appendChild(cv);
  const leg = document.createElement("div");
  leg.className = "hint";
  leg.innerHTML = `<span style="color:#f87171">■ 빨강 승</span> · <span style="color:#9aa4b1">■ 반반 · 무</span> · <span style="color:#60a5fa">■ 파랑 승</span> · 고리 = 거리 km (안 ${rngs[0]} ~ 밖 ${rngs[rngs.length - 1]}) · 위 = 빨강 기수 · 파랑 ${meta.blue_kt} kt`;
  wrap.appendChild(leg);
  renderPolarPos(meta);
}

function renderPolarPos(meta) {
  // 고른 자리 (거리 x 방위) -- 나침반: 칸 방향 = 파랑 기수, 고리 = 우리 속도 띠 (안 느림 · 가운데 보통 · 밖 빠름), 색 = 그 칸 판들 (확인 단계 반복 포함) 평균
  const box = $("sim-grid-pos");
  box.innerHTML = "";
  const sel = st.gridSel;
  if (!sel || sel.rng === undefined) { box.innerHTML = `<div class="hint">원판에서 자리를 누르면 그 자리의 방향 x 속도가 나온다</div>`; return; }
  const list = meta.cells.filter(c => c.rng === sel.rng && c.brg === sel.brg);
  if (!list.length) return;
  const bands = meta.band_ko || ["느림", "보통", "빠름"];
  const d = window.devicePixelRatio || 1, S = 220, cx = S / 2, cy = S / 2;
  const cv = document.createElement("canvas");
  cv.width = S * d; cv.height = S * d; cv.style.width = S + "px"; cv.style.height = S + "px";
  const g = cv.getContext("2d");
  g.setTransform(d, 0, 0, d, 0, 0);
  const hd = [...new Set(list.map(c => c.hrel))].sort((a, b) => a - b), sec = 2 * Math.PI / hd.length;
  const rings = bands.map((_, i) => [i, 26 + i * 26, 50 + i * 26]);
  const at = {};
  for (const c of list) (at[`${c.hrel}:${c.band}`] = at[`${c.hrel}:${c.band}`] || []).push(c);
  for (const h of hd) {
    for (const [bi, r0, r1] of rings) {
      const cl = at[`${h}:${bi}`];
      if (!cl) continue;
      const a0 = rad(h) - Math.PI / 2 - sec / 2, a1 = a0 + sec;
      g.beginPath(); g.arc(cx, cy, r1, a0 + 0.03, a1 - 0.03); g.arc(cx, cy, r0, a1 - 0.03, a0 + 0.03, true); g.closePath();
      g.fillStyle = scoreCol(cl.reduce((a, x) => a + SCORE[x.result.red], 0) / cl.length);
      g.fill();
      if (st.rec && st.rec.meta.no === meta.no && cl.some(x => x.k === st.rec.meta.cell)) { g.strokeStyle = "#fde047"; g.lineWidth = 2; g.stroke(); }
    }
    const a = rad(h) - Math.PI / 2;
    g.strokeStyle = "#cbd5e1"; g.lineWidth = 1;
    g.beginPath(); g.moveTo(cx + Math.cos(a) * 10, cy + Math.sin(a) * 10); g.lineTo(cx + Math.cos(a) * 22, cy + Math.sin(a) * 22); g.stroke();
  }
  g.fillStyle = COL.red;
  g.beginPath(); g.moveTo(cx, cy - 8); g.lineTo(cx + 5, cy + 6); g.lineTo(cx, cy + 3); g.lineTo(cx - 5, cy + 6); g.closePath(); g.fill();
  cv.onclick = e => {
    const rc = cv.getBoundingClientRect();
    const x = e.clientX - rc.left - cx, y = e.clientY - rc.top - cy, rr = Math.hypot(x, y);
    let ang = Math.atan2(x, -y); if (ang < 0) ang += 2 * Math.PI;
    const hi = Math.floor(((ang + sec / 2) % (2 * Math.PI)) / sec) % hd.length;
    const ring = rings.find(([, r0, r1]) => rr >= r0 && rr <= r1);
    if (!ring) return;
    const cl = at[`${hd[hi]}:${ring[0]}`];
    if (!cl) return;
    const cur = st.rec && st.rec.meta.no === meta.no ? cl.findIndex(x => x.k === st.rec.meta.cell) : -1;
    openCell(meta, cl[(cur + 1) % cl.length]);
  };
  const n = { win: 0, loss: 0, draw: 0 };
  list.forEach(c => { n[c.result.red]++; });
  const cap = document.createElement("div");
  cap.className = "hint";
  cap.innerHTML = `자리: 거리 ${sel.rng} km · 방위 ${sel.brg}° -- <span style="color:${COL.red}">빨강 승 ${n.win}</span> · <span style="color:${COL.blue}">파랑 승 ${n.loss}</span> · 무 ${n.draw}`
    + `<br>칸 방향 = 파랑 기수 · 고리 안 → 밖 = 우리 속도 ${bands.join(" · ")} · 누르면 그 판 (반복은 누를 때마다 다음)`;
  box.appendChild(cv);
  box.appendChild(cap);
}

function renderStrip(meta) {
  // 대회 출발 · 갈라 치기 기록 -- 판마다 작은 칸 (빨강 승 · 무 · 파랑 승), 누르면 그 판
  const wrap = $("sim-grid-charts"), box = $("sim-grid-pos");
  wrap.innerHTML = ""; box.innerHTML = "";
  const sq = c => {
    const b = document.createElement("span");
    Object.assign(b.style, { display: "inline-block", width: "13px", height: "13px", margin: "1px", borderRadius: "2px", cursor: "pointer",
                             background: RES_COL[c.result.red] || "#333", opacity: c.result.how === "격추" || c.result.how === "고도 실격" ? "1" : "0.65" });
    if (st.rec && st.rec.meta.no === meta.no && st.rec.meta.cell === c.k) b.style.outline = "2px solid #fde047";
    b.title = `${c.result.how} ${c.result.t} 초${c.pert !== undefined ? ` · 기수 ${c.pert >= 0 ? "+" : ""}${c.pert} 도` : ""}`;
    b.onclick = () => openCell(meta, c);
    return b;
  };
  if (meta.layout === "fork") {
    const fs = (meta.summary || {}).fork || {};
    const head = document.createElement("div");
    head.className = "hint";
    head.innerHTML = `#${meta.src} 의 진 판 갈라 치기 -- ` + Object.entries(fs).map(([bk, v]) =>
      `<b>${bk} 초 전</b>: 그대로 다시 ${Math.round(v.replay * 100)} % 같은 결과 · 흔든 갈래 패 ${Math.round(v.loss * 100)} % · 빠져나간 판 ${Math.round(v.escape * 100)} % (${v.src} 판)`).join("<br>")
      + ((meta.summary || {}).force_err ? `<br>기록 되밟기 오차 ${meta.summary.force_err}` : "");
    wrap.appendChild(head);
    const by = {};
    for (const c of meta.cells) (by[c.src_k] = by[c.src_k] || []).push(c);
    const tbl = document.createElement("div");
    Object.assign(tbl.style, { maxHeight: "340px", overflowY: "auto", marginTop: "6px" });
    for (const [k, list] of Object.entries(by)) {
      const row = document.createElement("div");
      Object.assign(row.style, { display: "flex", alignItems: "center", gap: "8px", fontSize: "11px" });
      const c0 = list[0];
      const lab = document.createElement("span");
      lab.style.minWidth = "150px";
      lab.textContent = `#${meta.src}-${k} ${c0.src_result.how} ${c0.src_result.t} 초`;
      row.appendChild(lab);
      for (const bk of meta.backs) {
        const grp = document.createElement("span");
        grp.title = `${bk} 초 전`;
        Object.assign(grp.style, { padding: "0 4px", borderLeft: "1px solid #334155" });
        for (const c of list.filter(x => x.back === bk)) grp.appendChild(sq(c));
        row.appendChild(grp);
      }
      tbl.appendChild(row);
    }
    wrap.appendChild(tbl);
    const leg = document.createElement("div");
    leg.className = "hint";
    leg.textContent = `칸 묶음 = 끝나기 ${meta.backs.join(" · ")} 초 전, 묶음 안 = 기수 ${meta.perts.join(" · ")} 도 (0 = 그대로 다시)`;
    wrap.appendChild(leg);
  } else {
    const strip = document.createElement("div");
    for (const c of meta.cells) strip.appendChild(sq(c));
    wrap.appendChild(strip);
  }
}

function renderPos(meta, pos) {
  // 고른 자리의 모든 방향 -- 나침반 (위 = 빨강 기수, 화살표 = 파랑 기수), 안 고리 그대로 · 바깥 고리 자리 바꿈.  누르면 그 판
  const box = $("sim-grid-pos");
  box.innerHTML = "";
  const sel = st.gridSel;
  if (!sel || !pos[`${sel.i}:${sel.j}`]) { box.innerHTML = `<div class="hint">바둑판에서 자리를 누르면 그 자리의 방향들이 나온다</div>`; return; }
  const list = pos[`${sel.i}:${sel.j}`];
  const d = window.devicePixelRatio || 1, S = 200, cx = S / 2, cy = S / 2;
  const cv = document.createElement("canvas");
  cv.width = S * d; cv.height = S * d; cv.style.width = S + "px"; cv.style.height = S + "px";
  const g = cv.getContext("2d");
  g.setTransform(d, 0, 0, d, 0, 0);
  const hd = [...new Set(list.map(c => c.hrel))].sort((a, b) => a - b), sec = 2 * Math.PI / hd.length;
  const rings = meta.swap ? [[0, 30, 62], [1, 64, 94]] : [[0, 30, 94]];
  const at = {};   // 방향 x 자리 바꿈 -> 판들 (같은 출발 반복이면 여럿)
  for (const c of list) (at[`${c.hrel}:${c.swap ? 1 : 0}`] = at[`${c.hrel}:${c.swap ? 1 : 0}`] || []).push(c);
  for (const h of hd) {
    for (const [sw, r0, r1] of rings) {
      const cl = at[`${h}:${sw}`];
      if (!cl) continue;
      const c = cl[0];
      const a0 = rad(h) - Math.PI / 2 - sec / 2, a1 = a0 + sec;
      g.beginPath(); g.arc(cx, cy, r1, a0 + 0.03, a1 - 0.03); g.arc(cx, cy, r0, a1 - 0.03, a0 + 0.03, true); g.closePath();
      if (cl.length > 1) {        // 반복 평균 (빨강 승 1 · 무 0.5 · 패 0)
        g.fillStyle = scoreCol(cl.reduce((a, x) => a + SCORE[x.result.red], 0) / cl.length);
      } else {
        g.fillStyle = RES_COL[c.result.red] || "#333";
        g.globalAlpha = c.result.how === "격추" ? 1 : 0.6;
      }
      g.fill();
      g.globalAlpha = 1;
      if (st.rec && st.rec.meta.no === meta.no && cl.some(x => x.k === st.rec.meta.cell)) { g.strokeStyle = "#fde047"; g.lineWidth = 2; g.stroke(); }
    }
    // 파랑 기수 화살표
    const a = rad(h) - Math.PI / 2;
    g.strokeStyle = "#cbd5e1"; g.lineWidth = 1;
    g.beginPath(); g.moveTo(cx + Math.cos(a) * 14, cy + Math.sin(a) * 14); g.lineTo(cx + Math.cos(a) * 26, cy + Math.sin(a) * 26); g.stroke();
  }
  g.fillStyle = COL.red;
  g.beginPath(); g.moveTo(cx, cy - 9); g.lineTo(cx + 6, cy + 7); g.lineTo(cx, cy + 3); g.lineTo(cx - 6, cy + 7); g.closePath(); g.fill();
  cv.onclick = e => {
    const rc = cv.getBoundingClientRect();
    const x = e.clientX - rc.left - cx, y = e.clientY - rc.top - cy, rr = Math.hypot(x, y);
    let ang = Math.atan2(x, -y); if (ang < 0) ang += 2 * Math.PI;
    const hi = Math.floor(((ang + sec / 2) % (2 * Math.PI)) / sec) % hd.length;
    const ring = rings.find(([, r0, r1]) => rr >= r0 && rr <= r1);
    if (!ring) return;
    const cl = at[`${hd[hi]}:${ring[0]}`];
    if (!cl) return;
    // 반복이면 누를 때마다 다음 반복 (지금 보는 판 다음)
    const cur = st.rec && st.rec.meta.no === meta.no ? cl.findIndex(x => x.k === st.rec.meta.cell) : -1;
    openCell(meta, cl[(cur + 1) % cl.length]);
  };
  const n = { win: 0, loss: 0, draw: 0 };
  list.forEach(c => { n[c.result.red]++; });
  const st_ = meta.step / 1000;
  const cap = document.createElement("div");
  cap.className = "hint";
  cap.innerHTML = `자리: 빨강 기준 오른쪽 ${(sel.i * st_).toFixed(1)} km · 앞 ${(sel.j * st_).toFixed(1)} km -- `
    + `<span style="color:${COL.red}">빨강 승 ${n.win}</span> · <span style="color:${COL.blue}">파랑 승 ${n.loss}</span> · 무 ${n.draw}`
    + `<br>안 고리 = 그대로 (빨강 모델 가운데) · 바깥 고리 = 자리 바꿈 · 칸 방향 = 파랑 기수 · 누르면 그 판${(meta.reps || 1) > 1 ? " (반복은 누를 때마다 다음 판)" : ""}`;
  box.appendChild(cv);
  box.appendChild(cap);
}

async function openCell(meta, c) {
  const rec = await fetch(`/api/sim_cell?id=${encodeURIComponent(meta.id)}&k=${c.k}`).then(x => x.json()).catch(() => null);
  if (!rec || !rec.frames) { status("그 판을 못 불러왔어요", true); return; }
  sheet(null);
  st.rec = rec;
  st.mode = "play"; st.t = 0; st.playing = true; st.last = performance.now();
  $("sim-play").textContent = "멈춤";
  renderReport(rec.meta);
  renderGrid(meta);
  const sw = c.swap ? " · 자리 바꿈" : "", st_ = (meta.step || 1000) / 1000, rp = (meta.reps || 1) > 1 ? ` · 반복 ${(c.rep || 0) + 1}/${meta.reps}` : "";
  const where = meta.layout === "fork" ? `#${meta.src}-${c.src_k} 를 ${c.t_fork} 초까지 그대로, 기수 ${c.pert >= 0 ? "+" : ""}${c.pert} 도 (원래 ${c.src_result.how})`
    : meta.layout === "arena" ? (c.scen ? `대진 ${(c.match || 0) + 1} · ${SCEN_KO[c.scen] || c.scen} · ${c.red.kt} kt` : `대회 출발 (옛 나란히) ${c.swap ? "빨강 동쪽" : "빨강 서쪽"} · ${c.red.kt} kt`)
    : meta.layout === "polar" ? `거리 ${c.rng} km · 방위 ${c.brg}° · 파랑 기수 +${c.hrel}° · 우리 ${c.rkt} kt (${(meta.band_ko || [])[c.band] || ""})${c.stage === 2 ? ` · 확인 반복 ${c.rep}` : ""}`
    : `오른쪽 ${(c.i * st_).toFixed(1)} km · 앞 ${(c.j * st_).toFixed(1)} km · 파랑 기수 +${c.hrel}°${sw}${rp}`;
  status(`#${meta.no}-${c.k} (${where}) -- ${resultText(rec.meta)}`);
  requestAnimationFrame(tick);
}

function reveal() {
  if (!st.rec || !st.rec.meta.result) return;
  const n = ((st.rec.meta.report || {}).items || []).length;
  status(`#${st.rec.meta.no} -- ${resultText(st.rec.meta)}${n ? `  · 리포트 ${n} 건` : ""}`);
  renderReport(st.rec.meta);
  loadList();
}

const SEV = { high: "▲", mid: "●", low: "·" };

function renderReport(meta) {
  // 교전 리포트 -- 항목을 누르면 그 시점으로 가서 멈춘다
  const box = $("sim-rep"), sum = $("sim-rep-sum");
  box.innerHTML = "";
  sum.textContent = "";
  const R = meta && meta.report;
  if (!R) { box.innerHTML = `<div class="hint">판이 끝나면 여기에 붙는다</div>`; return; }
  if (R.error) { box.innerHTML = `<div class="hint">리포트 실패: ${esc(R.error)}</div>`; return; }
  const S = R.summary || {};
  if (S.red && S.blue) {
    sum.innerHTML = SIDES.map(s => `<span style="color:${COL[s]}">${s === "red" ? "빨강" : "파랑"}</span> 공세 ${(S[s].off * 100).toFixed(0)}% · 방어 ${(S[s].dfn * 100).toFixed(0)}% · 사격 ${S[s].wez_s} 초 · ${S[s].kt} kt`).join("<br>");
  }
  if (!R.items.length) { box.innerHTML = `<div class="hint">눈에 띄는 문제 없음</div>`; return; }
  for (const it of R.items) {
    const row = document.createElement("div");
    row.className = `sim-rep-item ${it.sev}`;
    const who = it.side === "both" ? "양쪽" : it.side === "red" ? "빨강" : "파랑";
    const col = it.side === "both" ? "#cbd5e1" : COL[it.side];
    row.innerHTML = `<span class="sev">${SEV[it.sev] || "·"}</span>
      <span class="ttl"><b style="color:${col}">${who}</b> ${esc(it.ko)} <span class="en">${esc(it.en)}</span></span>
      <span class="tm">${it.t0}~${it.t1} 초</span>
      <span class="dt">${esc(it.detail)}</span>`;
    row.onclick = () => {
      if (!st.rec) return;
      sheet(null);
      st.mode = "play"; st.playing = false;
      $("sim-play").textContent = "재생";
      st.t = Math.max(0, it.t0 - 1);
      draw();
    };
    box.appendChild(row);
  }
}

function liveStart(meta) {
  const fr = { t: [] };
  for (const s of SIDES) fr[s] = { x: [], y: [], alt: [], hdg: [], kt: [], hp: [], wez: [], dh: [], dv: [] };
  st.rec = { meta: { ...meta, result: null }, frames: fr };
  renderReport(null);
  st.live = true;
  st.mode = "play";
  st.t = 0;
  st.playing = true;
  st.last = performance.now();
  $("sim-play").textContent = "멈춤";
  status("전투 중 (실시간)");
  requestAnimationFrame(tick);
}

function liveFrames(k0, f) {
  const R = st.rec.frames;
  if (R.t.length !== k0) return;
  R.t.push(...f.t);
  for (const s of SIDES) for (const k of Object.keys(R[s])) R[s][k].push(...f[s][k]);
}

function setRec(rec) {
  st.rec = rec;
  st.mode = "play";
  st.t = 0;
  // 이 기록의 출발 · 모델 · 환경을 배치로 -- "배치" 를 누르면 그대로 고쳐 다시 돌릴 수 있다
  for (const s of SIDES) {
    const m = rec.meta[s];
    Object.assign(st.spawn[s], { x: +m.x, y: +m.y, hdg: +m.hdg, kt: +m.kt, health: +m.health, spec: m.spec, label: m.label || m.spec });
    fillModels(s);
  }
  $("sim-engine").value = rec.meta.engine || "gpu";          // 엔진 칸이 없는 기록은 첫 판 (GPU 만 있던 때)
  renderReport(rec.meta);
  save();
  draw();
}

function resultText(m) {
  const r = m.result || {};
  const w = { win: "빨강 승", loss: "파랑 승", draw: "무승부" }[r.red] || r.red;
  return `${w} (${r.how}, ${r.t} 초, 체력 빨강 ${r.health?.[0]} · 파랑 ${r.health?.[1]}, ${(m.engine || "gpu") === "gpu" ? "GPU 학습 시뮬" : "CPU 대회 환경"})`;
}

function status(t, bad) {
  const el = $("sim-status");
  el.textContent = t;
  el.classList.toggle("bad", !!bad);
}

async function loadList() {
  const d = await fetch("/api/sim_list").then(r => r.json()).catch(() => ({ rows: [] }));
  const el = $("sim-list");
  el.innerHTML = "";
  if (!d.rows || !d.rows.length) { el.innerHTML = `<div class="hint">아직 기록이 없어요</div>`; return; }
  for (const m of d.rows) {
    const row = document.createElement("div");
    row.className = "sim-item" + (st.rec && st.rec.meta.id === m.id ? " on" : "");
    const r = m.result || {};
    const tag = { win: "승", loss: "패", draw: "무" }[r.red] || "?";
    row.innerHTML = `<span class="res ${r.red}">${tag}</span>
      <span class="nm"><b class="no">#${m.no ?? "?"}</b> ${esc(m.name || "")}${(() => { const k = ((m.report || {}).items || []).filter(x => x.sev === "high").length; return k ? ` <span class="warn">▲${k}</span>` : ""; })()}</span>
      <span class="who"><b style="color:${COL.red}">${esc(m.red.label || m.red.spec)}</b> vs <b style="color:${COL.blue}">${esc(m.blue.label || m.blue.spec)}</b></span>
      <span class="when">${esc(m.when)} · ${(m.engine || "gpu") === "gpu" ? "GPU" : "CPU"} · ${esc(r.how || "")} ${r.t ?? ""} 초</span>`;
    if (m.kind === "grid") {
      const s = m.summary || {};
      row.innerHTML = `<span class="res grid">판</span>
        <span class="nm"><b class="no">#${m.no}</b> ${LAYOUT_KO[m.layout || "board"] || "바둑판"} ${s.n} 판 ${esc(m.name || "")}</span>
        <span class="who"><b style="color:${COL.red}">${esc(m.red.label || m.red.spec)}</b> 승 ${s.red_win} vs <b style="color:${COL.blue}">${esc(m.blue.label || m.blue.spec)}</b> 승 ${s.blue_win} · 무 ${s.draw}</span>
        <span class="when">${esc(m.when)} · GPU · ${m.sim_s} 초</span>`;
      row.onclick = async () => {
        const rec = await fetch(`/api/sim_get?id=${encodeURIComponent(m.id)}`).then(x => x.json());
        if (rec && rec.meta) { st.gridSel = null; renderGrid(rec.meta); status(`#${m.no} 바둑판 -- 자리를 누르면 방향들, 방향을 누르면 그 판`); if (window.innerWidth <= 900) sheet("records"); }
      };
      el.appendChild(row);
      continue;
    }
    row.onclick = async () => {
      const rec = await fetch(`/api/sim_get?id=${encodeURIComponent(m.id)}`).then(x => x.json());
      if (rec && rec.frames) {
        sheet(null);
        setRec(rec);
        status(`#${rec.meta.no} -- ${resultText(rec.meta)}`);
        st.playing = true; st.last = performance.now();
        $("sim-play").textContent = "멈춤";
        requestAnimationFrame(tick);
        loadList();
      }
    };
    el.appendChild(row);
  }
}

const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// ----------------------------------------------------------------------------- 재생

function tick(now) {
  if (!st.playing || !st.rec) return;
  const dt = (now - st.last) / 1000;
  st.last = now;
  const tEnd = Math.max(0, (st.rec.frames.t.length - 1) * DT);
  st.t = Math.min(tEnd, st.t + dt * st.speed);
  draw();
  if (st.t >= tEnd && !st.live) { st.playing = false; $("sim-play").textContent = "재생"; reveal(); return; }
  requestAnimationFrame(tick);                    // 실시간 중이면 다음 프레임이 올 때까지 끝에서 기다린다
}

function frameAt(k) {
  const f = st.rec.frames, o = {};
  for (const s of SIDES) {
    const a = f[s];
    o[s] = { x: a.x[k], y: a.y[k], alt: a.alt[k], hdg: a.hdg[k], kt: a.kt[k], hp: a.hp[k], wez: a.wez[k], dh: a.dh[k], dv: a.dv[k] };
  }
  return o;
}

// ----------------------------------------------------------------------------- 그리기

function draw() {
  if (!st.inited) return;
  drawMap();
  drawAlt();
  sideText();
  const n = st.rec ? st.rec.frames.t.length : 0;
  $("sim-time").value = n > 1 ? st.t / ((n - 1) * DT) : 0;
  $("sim-tlabel").textContent = st.mode === "play" && st.rec
    ? `${st.rec.meta.no ? "#" + st.rec.meta.no + " · " : ""}${st.t.toFixed(1)} / ${(Math.max(0, n - 1) * DT).toFixed(1)} 초${st.live ? " (계산 중)" : ""}`
    : "배치 중 -- 지도를 눌러 놓기";
  $("sim-edit").disabled = st.mode === "edit";
  // 신경망 칸 (`nn.js`) 이 읽는 지금 순간 -- 기록 번호 · 격자 칸 · 프레임
  window.__simNow = st.mode === "play" && st.rec && st.rec.meta.id && !st.live
    ? { id: st.rec.meta.id, k: st.rec.meta.cell ?? 0, f: Math.round(st.t / DT), n, playing: st.playing } : null;
}

function geom(a, b) {
  // a 가 b 를 보는 기하: 거리, ATA (a 기수와 시선 사이), AA (b 꼬리 방향과 시선 사이 = 0 이면 a 가 b 의 정6시)
  const dx = b.x - a.x, dy = b.y - a.y, r = Math.hypot(dx, dy);
  const los = Math.atan2(dx, dy) * 180 / Math.PI;
  return { r, ata: Math.abs(norm(los - a.hdg)), aa: Math.abs(norm(los - b.hdg)) };
}

function drawMap() {
  const c = $("sim-map"), g = c.getContext("2d"), d = window.devicePixelRatio || 1;
  const [W, H] = dims();
  g.setTransform(d, 0, 0, d, 0, 0);
  g.fillStyle = "#0b0e12";
  g.fillRect(0, 0, W, H);
  let A, B, k = 0;
  const playing = st.mode === "play" && st.rec && st.rec.frames.t.length;
  if (playing) {
    const n = st.rec.frames.t.length;
    k = Math.min(n - 1, Math.max(0, Math.round(st.t / DT)));
    const fr = frameAt(k);
    A = fr.red; B = fr.blue;
    fit(A, B, W, H);
  } else {
    A = st.spawn.red; B = st.spawn.blue;
    if (!st.drag) editView();                     // 누르고 있는 동안은 지도를 안 움직인다 (기수 각이 틀어지지 않게)
  }
  // 격자 -- 화면에 16 줄 아래가 되게 0.5 / 1 / 2 / 5 km
  const span = W / st.view.scale;
  const step = [500, 1000, 2000, 5000, 10000, 20000].find(s => span / s < 16) || 50000;
  const [x0, y1] = s2w(0, 0), [x1, y0] = s2w(W, H);
  g.lineWidth = 1;
  for (let x = Math.floor(x0 / step) * step; x <= x1; x += step) {
    const [sx] = w2s(x, 0);
    g.strokeStyle = x === 0 ? "#3a4552" : "#1a2028";
    g.beginPath(); g.moveTo(sx, 0); g.lineTo(sx, H); g.stroke();
  }
  for (let y = Math.floor(y0 / step) * step; y <= y1; y += step) {
    const [, sy] = w2s(0, y);
    g.strokeStyle = y === 0 ? "#3a4552" : "#1a2028";
    g.beginPath(); g.moveTo(0, sy); g.lineTo(W, sy); g.stroke();
  }
  g.fillStyle = "#5b6672";
  g.font = "11px Segoe UI, sans-serif";
  g.fillText(`격자 ${step >= 1000 ? step / 1000 + " km" : step + " m"} · 위 = 북`, 8, H - 8);
  if (playing) {
    // 궤적: 전체는 흐리게, 최근 10 초는 진하게
    for (const s of SIDES) {
      const a = st.rec.frames[s];
      for (const [from, alpha] of [[0, 0.25], [Math.max(0, k - 200), 0.9]]) {
        g.strokeStyle = COL[s];
        g.globalAlpha = alpha;
        g.lineWidth = alpha > 0.5 ? 2 : 1;
        g.beginPath();
        for (let i = from; i <= k; i++) {
          const [sx, sy] = w2s(a.x[i], a.y[i]);
          i === from ? g.moveTo(sx, sy) : g.lineTo(sx, sy);
        }
        g.stroke();
      }
      g.globalAlpha = 1;
    }
  }
  if (!playing && $("sim-g-show") && $("sim-g-show").checked) drawGridPreview(g);
  // 둘 사이 선 + 거리
  const [ax, ay] = w2s(A.x, A.y), [bx, by] = w2s(B.x, B.y);
  g.setLineDash([4, 4]);
  g.strokeStyle = "#4b5563";
  g.beginPath(); g.moveTo(ax, ay); g.lineTo(bx, by); g.stroke();
  g.setLineDash([]);
  const gr = geom(A, B), gb = geom(B, A);
  g.fillStyle = "#9aa4b1";
  g.font = "12px Segoe UI, sans-serif";
  g.fillText(`${(gr.r / 1000).toFixed(2)} km`, (ax + bx) / 2 + 6, (ay + by) / 2 - 6);
  for (const s of SIDES) {
    const p = s === "red" ? A : B;
    plane(g, p, COL[s], playing ? !!p.wez : false, !playing && s === st.active);
    if (!playing) {
      const [hx, hy] = handlePos(s), [sx, sy] = w2s(p.x, p.y);
      g.strokeStyle = COL[s];
      g.lineWidth = 1.5;
      g.beginPath(); g.moveTo(sx, sy); g.lineTo(hx, hy); g.stroke();
      g.fillStyle = COL[s];
      g.beginPath(); g.arc(hx, hy, 7, 0, Math.PI * 2); g.fill();
      if (st.drag && st.drag.side === s) {
        g.fillStyle = "#e5e7eb";
        g.font = "bold 13px Segoe UI, sans-serif";
        g.fillText(`기수 ${Math.round(p.hdg)}°`, sx + 14, sy + 22);
      }
    }
  }
  // 맨 위 체력 막대 (빨강 왼쪽 · 파랑 오른쪽) -- 재생 중이면 지금 체력, 배치 중이면 정한 체력
  const hpOf = a => (a.hp !== undefined ? a.hp : a.health);
  const bw = (W - 30) / 2;
  for (const [i, s, a] of [[0, "red", A], [1, "blue", B]]) {
    const x0 = 10 + i * (bw + 10), v = Math.max(0, Math.min(1, +hpOf(a) || 0));
    g.fillStyle = "#1f2630";
    g.fillRect(x0, 6, bw, 18);
    g.fillStyle = COL[s];
    g.fillRect(i ? x0 + bw * (1 - v) : x0, 6, bw * v, 18);
    g.fillStyle = "#0b0e12";
    g.font = "bold 13px Segoe UI, sans-serif";
    g.textAlign = i ? "right" : "left";
    g.fillText(`${s === "red" ? "빨강" : "파랑"} 체력 ${v.toFixed(2)}`, i ? x0 + bw - 6 : x0 + 6, 20);
    g.textAlign = "left";
  }
  // 그 아래 글: 두 쪽 각도
  g.font = (W > 560 ? 12 : 11) + "px Segoe UI, sans-serif";
  const line = (s, a, gg) => `${s === "red" ? "빨강" : "파랑"}  ATA ${gg.ata.toFixed(0)}°  AA ${gg.aa.toFixed(0)}°${a.alt !== undefined ? `  ${a.kt.toFixed(0)} kt  ${a.alt.toFixed(0)} ft${a.wez ? "  사격 구역" : ""}` : `  기수 ${Math.round(a.hdg)}°  ${a.kt} kt`}`;
  g.fillStyle = COL.red; g.fillText(line("red", A, gr), 10, 40);
  g.fillStyle = COL.blue; g.fillText(line("blue", B, gb), 10, 56);
  if (W > 560) {
    g.fillStyle = "#6b7685";
    g.font = "11px Segoe UI, sans-serif";
    g.fillText("ATA = 내 기수와 상대 사이 각 · AA = 상대 꼬리 방향과 나 사이 각 (0 = 정6시)", 10, 72);
  }
  if (playing && st.rec.meta.result && k === st.rec.frames.t.length - 1) {
    g.font = "bold 15px Segoe UI, sans-serif";
    g.fillStyle = "#fbbf24";
    g.fillText(resultText(st.rec.meta), 10, H - 28);
  }
}

function drawGridPreview(g) {
  // 바둑판 자리 (빨강 배치 기준) -- 교차점마다 점
  const cfg = gridCfg(), c = st.spawn.red, N = Math.round(cfg.half / cfg.step), ch = rad(c.hdg);
  g.globalAlpha = 0.5;
  g.fillStyle = COL.blue;
  for (let i = -N; i <= N; i++) {
    for (let k = -N; k <= N; k++) {
      if (Math.hypot(i * cfg.step, k * cfg.step) < 300) continue;
      const u = i * cfg.step, v = k * cfg.step;
      const [sx, sy] = w2s(c.x + v * Math.sin(ch) + u * Math.cos(ch), c.y + v * Math.cos(ch) - u * Math.sin(ch));
      g.beginPath(); g.arc(sx, sy, 2.5, 0, Math.PI * 2); g.fill();
    }
  }
  g.globalAlpha = 1;
}

function fit(A, B, W, H) {
  // 재생 중 -- 두 기체 가운데를 화면 가운데로, 둘 사이가 화면의 60 % 안에 들게 (최소 창 3 km), 배율은 부드럽게
  st.view.cx = (A.x + B.x) / 2;
  st.view.cy = (A.y + B.y) / 2;
  const need = Math.max(3000, Math.abs(A.x - B.x) / 0.6, Math.abs(A.y - B.y) / 0.6 * (W / H));
  st.view.scale += (W / need - st.view.scale) * 0.15;
}

function plane(g, p, col, wez, active) {
  const [sx, sy] = w2s(p.x, p.y), h = rad(p.hdg);
  // 사격 구역 (공격 범위): 기수 +-WEZ_DEG (30 도) · 1,500 m -- 배치 중에도 보이게 채움 + 테두리, 재생 중 그 안에 들면 진하게
  const R = WEZ_R * st.view.scale, r0 = 150 * st.view.scale;
  const a0 = h - Math.PI / 2 - rad(WEZ_DEG), a1 = h - Math.PI / 2 + rad(WEZ_DEG);
  g.beginPath();
  g.arc(sx, sy, R, a0, a1);
  g.arc(sx, sy, r0, a1, a0, true);
  g.closePath();
  g.fillStyle = col;
  g.globalAlpha = wez ? 0.45 : 0.2;
  g.fill();
  g.globalAlpha = wez ? 1 : 0.7;
  g.strokeStyle = col;
  g.lineWidth = 1.5;
  g.stroke();
  g.globalAlpha = 1;
  if (R > 40) {
    g.fillStyle = col;
    g.font = "10px Segoe UI, sans-serif";
    g.fillText("1.5 km", sx + Math.cos(h - Math.PI / 2) * (R + 4) - 14, sy + Math.sin(h - Math.PI / 2) * (R + 4));
  }
  if (active) {                                   // 놓을 쪽 표시
    g.strokeStyle = col;
    g.globalAlpha = 0.6;
    g.lineWidth = 2;
    g.beginPath(); g.arc(sx, sy, 24, 0, Math.PI * 2); g.stroke();
    g.globalAlpha = 1;
  }
  g.save();
  g.translate(sx, sy);
  g.rotate(h);
  g.fillStyle = col;
  g.strokeStyle = wez ? "#fde047" : "#0b0e12";
  g.lineWidth = wez ? 2 : 1;
  g.beginPath();
  g.moveTo(0, -18); g.lineTo(13, 14); g.lineTo(0, 7); g.lineTo(-13, 14); g.closePath();
  g.fill(); g.stroke();
  g.restore();
}

function drawAlt() {
  const c = $("sim-alt"), g = c.getContext("2d"), d = window.devicePixelRatio || 1;
  const W = c.width / d, H = c.height / d;
  g.setTransform(d, 0, 0, d, 0, 0);
  g.fillStyle = "#0b0e12";
  g.fillRect(0, 0, W, H);
  const L = 48, R = 8, T = 6, Bm = 16;
  let lo = 18800, hi = 21200;
  const has = st.rec && st.rec.frames.t.length;
  if (has) for (const s of SIDES) for (const v of st.rec.frames[s].alt) { lo = Math.min(lo, v - 100); hi = Math.max(hi, v + 100); }
  const n = has ? Math.max(st.rec.frames.t.length, Math.round(((st.rec.meta.t_max || 120) / DT))) : 2400;
  const X = i => L + (W - L - R) * i / Math.max(1, n - 1);
  const Y = v => T + (H - T - Bm) * (hi - v) / (hi - lo);
  g.font = "10px Segoe UI, sans-serif";
  for (const v of [19000, 20000, 21000]) {
    g.strokeStyle = v === 20000 ? "#2a323c" : "#7f1d1d";
    g.setLineDash(v === 20000 ? [] : [4, 3]);
    g.beginPath(); g.moveTo(L, Y(v)); g.lineTo(W - R, Y(v)); g.stroke();
    g.fillStyle = "#6b7685";
    g.fillText(`${v / 1000}k ft`, 4, Y(v) + 3);
  }
  g.setLineDash([]);
  g.fillStyle = "#6b7685";
  g.fillText("고도 -- 점선 = 실격선 ±1,000 ft · 누르면 그 시점으로", L, H - 3);
  if (!has) return;
  for (const s of SIDES) {
    const a = st.rec.frames[s].alt;
    g.strokeStyle = COL[s];
    g.lineWidth = 1.5;
    g.beginPath();
    for (let i = 0; i < a.length; i++) i ? g.lineTo(X(i), Y(a[i])) : g.moveTo(X(i), Y(a[i]));
    g.stroke();
  }
  const k = Math.round(st.t / DT);
  g.strokeStyle = "#e5e7eb";
  g.beginPath(); g.moveTo(X(k), T); g.lineTo(X(k), H - Bm); g.stroke();
}

function sideText() {
  const k = spawnNow();
  for (const b of document.querySelectorAll(".sim-spawns button[data-sp]")) b.classList.toggle("on", b.dataset.sp === k);
  for (const b of document.querySelectorAll(".sim-fav")) {
    const f = isFav(st.spawn[b.dataset.side].spec);
    b.classList.toggle("is-fav", f);
    b.textContent = f ? "★" : "☆";
  }
  for (const s of SIDES) {
    const p = st.spawn[s];
    const el = document.querySelector(`.sim-cur[data-side=${s}]`);
    if (el) el.textContent = p.label || p.spec || "(위에서 모델 고르기)";
    for (const k of ["x", "y", "hdg", "kt", "health"]) {
      const inp = document.querySelector(`.sim-${k}[data-side=${s}]`);
      if (inp && document.activeElement !== inp) inp.value = k === "health" ? p[k] : Math.round(p[k]);
    }
  }
}
