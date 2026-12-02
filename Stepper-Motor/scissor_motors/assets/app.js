const ui = new WebUI();
const $ = (sel, root = document) => root.querySelector(sel);

const log = $('#log');
const history = [];
let historyPos = 0;
const motorCards = {};
const steps = {};          // last known position of each motor, from status
let busy = false;

// ---- Jogging and turning. A tap moves one step; holding (a button or an arrow key)
// sends the next step each time the last one finishes, so it keeps going until you
// let go. It stops by itself if a step didn't move anything (a limit, or drivers off).
let hold = null;           // {next: sends one step, read: position now, from, btn, key}
let waiting = false;       // a step was sent and we haven't seen the move finish yet
let waitingSince = 0;

function stepHold(h) {
  h.from = h.read();
  h.next();
  waiting = true;
  waitingSince = Date.now();
}

function startHold(h) {
  if (waiting && Date.now() - waitingSince > 4000) waiting = false;   // a reply got lost
  if (busy || waiting) return false;
  hold = h;
  h.btn?.classList.add('held');
  stepHold(h);
  return true;
}

function releaseHold() {
  if (hold) hold.btn?.classList.remove('held');
  hold = null;
}

function jogHold(motor, dir, root, btn) {
  return {
    btn,
    read: () => steps[motor === 'both' ? 'a' : motor],
    next: () => send(`mm ${motor} ${dir * (parseFloat($('.jog-step', root).value) || 1)}`),
  };
}

function attachHold(btn, makeHold) {
  btn.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    if (startHold(makeHold())) btn.setPointerCapture?.(e.pointerId);
  });
  ['pointerup', 'pointercancel', 'lostpointercapture'].forEach((ev) => btn.addEventListener(ev, releaseHold));
  btn.addEventListener('contextmenu', (e) => e.preventDefault());
}

function attachJog(root, motor) {
  root.querySelectorAll('.jog-btn').forEach((btn) =>
    attachHold(btn, () => jogHold(motor, parseInt(btn.dataset.dir, 10), root, btn)));
}

function print(text) {
  log.textContent += text + '\n';
  const lines = log.textContent.split('\n');
  if (lines.length > 400) log.textContent = lines.slice(-400).join('\n');
  log.scrollTop = log.scrollHeight;
}

function send(line) {
  line = line.trim();
  if (!line) return;
  ui.send_message('command', { line });
}

ui.on_connect(() => {
  $('#conn').textContent = 'connected';
  $('#conn').className = 'pill on';
});
ui.on_disconnect(() => {
  $('#conn').textContent = 'disconnected';
  $('#conn').className = 'pill off';
});

ui.on_message('output', (data) => print(data.text));

ui.on_message('status', (data) => {
  busy = data.busy;
  $('#busy').textContent = data.busy ? 'moving' : 'idle';
  $('#busy').className = 'pill ' + (data.busy ? 'moving' : 'idle');
  for (const m of data.motors) {
    let card = motorCards[m.name];
    if (!card) card = motorCards[m.name] = makeMotorCard(m.name, data.range);
    steps[m.name] = m.steps;
    $('.steps', card).textContent = m.steps;
    $('.nut', card).textContent = m.nut_mm.toFixed(2) + ' mm';
    $('.ext', card).textContent = m.ext_mm.toFixed(1) + ' mm';
    $('.limit', card).textContent = m.limit;
    const en = $('.en', card);
    en.textContent = m.enabled ? 'on' : 'off';
    en.className = 'pill en ' + (m.enabled ? 'on' : 'off');
    drawTravel(card, m);
    drawCalibration(card, m);
    const free = $('.free-jog', card);
    free.checked = !m.soft;
    free.parentElement.classList.toggle('on', !m.soft);
    $('.reverse', card).checked = !!m.inverted;
  }
  if (data.tilt) drawTilt(data.tilt);
  drawSpeed(data);
  if (!data.busy && waiting) {
    waiting = false;
    if (hold) {
      if (hold.read() === hold.from) releaseHold();   // didn't move: at a limit, or drivers off
      else stepHold(hold);
    }
  }
});

// ---- TV angle. The board's angle is + when lift b is further out; on the page + means
// the screen turns left as seen from in front, which is the same unless lift a is on the right.
let lastTilt = null;
const swapBox = $('#tv-swap');
try { swapBox.checked = localStorage.getItem('tv-swap') === '1'; } catch (e) { /* no storage */ }
const side = () => (swapBox.checked ? -1 : 1);         // page angle = board angle * side()

function turnHold(turn, btn, key) {
  return {
    btn, key,
    read: () => `${steps.a},${steps.b}`,
    next: () => send(`tiltby ${turn * side() * (parseFloat($('#tv-step').value) || 1)}`),
  };
}

function fmtAngle(a) {
  if (Math.abs(a) < 0.05) return '0.0° level';
  return `${Math.abs(a).toFixed(1)}° ${a > 0 ? 'left' : 'right'}`;
}

function drawTilt(t) {
  lastTilt = t;
  const s = side();
  $('#tv-angle').textContent = fmtAngle(t.angle * s);
  $('#tv-margin').textContent = t.margin;
  const err = $('#tv-error');
  err.hidden = !t.error;
  err.textContent = t.error || '';
  const pill = $('#tv-compact');
  const fast = t.mode === 'fast';
  document.querySelectorAll('input[name="tv-mode"]').forEach((r) => { r.checked = r.value === t.mode; });
  $('#tv-mode-hint').textContent = fast
    ? 'Fastest turning: both lifts move on every turn, one out and one in, so it turns about twice as fast; the TV sits further from the wall.'
    : 'Most compact: every turn puts both lifts as far back as they can go for that angle; only one lift moves at a time.';
  if (t.error) {
    $('#tv-range').textContent = '';
    pill.textContent = '';
  } else {
    const [lo, hi] = [t.min * s, t.max * s].sort((x, y) => x - y);
    $('#tv-range').textContent = `reaches ${fmtAngle(lo)} to ${fmtAngle(hi)}`;
    if (t.in_pose !== undefined) {           // not sent mid-move
      const name = fast ? 'fast pose' : 'most compact';
      pill.textContent = t.in_pose ? name : `not in ${name}`;
      pill.className = 'pill ' + (t.in_pose ? 'yes' : 'no');
    }
  }
  drawTopView(t, s);
}

// Top view, true to scale: wall at the top, lifts pushing the TV toward you (bottom).
function drawTopView(t, s) {
  const svg = $('#tv-view');
  const reach = Math.max(t.ext[0], t.ext[1], ...(t.win ? t.win.flat() : [])) + (t.margin || 0);
  const k = Math.min(200 / t.spacing, 118 / Math.max(reach, 1));
  const wallY = 16, half = (t.spacing * k) / 2;
  // left-hand lift is a unless a is on the right
  const lifts = [{ name: 'a', i: 0 }, { name: 'b', i: 1 }];
  if (s < 0) lifts.reverse();
  lifts[0].x = 150 - half;
  lifts[1].x = 150 + half;
  let out = `<line class="wall" x1="10" y1="${wallY}" x2="290" y2="${wallY}"/>`;
  for (const l of lifts) {
    l.y = wallY + t.ext[l.i] * k;
    if (t.win) {
      const [lo, hi] = t.win[l.i];
      out += `<line class="win" x1="${l.x}" y1="${wallY + lo * k}" x2="${l.x}" y2="${wallY + hi * k}"/>`;
    }
    out += `<line class="lift" x1="${l.x}" y1="${wallY}" x2="${l.x}" y2="${l.y}"/>`;
    out += `<text x="${l.x + 6}" y="${wallY + 14}">${l.name}</text>`;
  }
  // the TV: through both lift ends, a bit wider than the lifts, with a tick showing where it faces
  const [p, q] = lifts, dx = q.x - p.x, dy = q.y - p.y, len = Math.hypot(dx, dy);
  const ux = dx / len, uy = dy / len, over = 0.25 * len;
  const cx = (p.x + q.x) / 2, cy = (p.y + q.y) / 2;
  out += `<line class="screen" x1="${p.x - ux * over}" y1="${p.y - uy * over}" x2="${q.x + ux * over}" y2="${q.y + uy * over}"/>`;
  out += `<line class="face" x1="${cx}" y1="${cy}" x2="${cx - uy * 16}" y2="${cy + ux * 16}"/>`;
  out += `<text x="12" y="11">wall</text>`;
  svg.innerHTML = out;
}

function drawSpeed(data) {
  for (const [id, v] of [['#speed-input', data.speed], ['#accel-input', data.accel]]) {
    const input = $(id);
    if (v !== undefined && document.activeElement !== input) input.value = v;
  }
  if (data.speed_limit) $('#speed-input').max = data.speed_limit;
}
$('#speed-form').addEventListener('submit', (e) => {
  e.preventDefault();
  const v = parseFloat($('#speed-input').value), a = parseFloat($('#accel-input').value);
  if (Number.isFinite(v)) send(`speed ${v}`);
  if (Number.isFinite(a)) send(`accel ${a}`);
  document.activeElement?.blur();
});
document.querySelectorAll('input[name="tv-mode"]').forEach((r) =>
  r.addEventListener('change', () => { if (r.checked) send(`tiltmode ${r.value}`); r.blur(); }));

document.querySelectorAll('#tv-jog .jog-btn').forEach((btn) =>
  attachHold(btn, () => turnHold(parseInt(btn.dataset.turn, 10), btn)));
$('#tv-level').addEventListener('click', () => send('tilt 0'));
$('#tv-goto').addEventListener('submit', (e) => {
  e.preventDefault();
  const v = parseFloat($('#tv-input').value);
  if (Number.isFinite(v)) send(`tilt ${v * side()}`);
});
swapBox.addEventListener('change', () => {
  try { localStorage.setItem('tv-swap', swapBox.checked ? '1' : '0'); } catch (e) { /* no storage */ }
  if (lastTilt) drawTilt(lastTilt);
});

// Arrow keys: ← turns left, → turns right; hold to keep turning. Ignored while typing.
document.addEventListener('keydown', (e) => {
  if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
  if (!$('#tv-keys').checked || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.target.closest?.('textarea, select, input:not([type="checkbox"]):not([type="radio"])')) return;
  e.preventDefault();
  if (hold && hold.key === e.key) return;              // already turning; key repeat
  const turn = e.key === 'ArrowLeft' ? 1 : -1;
  startHold(turnHold(turn, $(`#tv-jog [data-turn="${turn}"]`), e.key));
});
document.addEventListener('keyup', (e) => { if (hold && hold.key && hold.key === e.key) releaseHold(); });
window.addEventListener('blur', releaseHold);

// Measured points, with the model's value beside each so you can see how far off it is.
const MODES = { model: 'geometry model', offset: 'model + 1 point', measured: 'your measurements' };
function drawCalibration(card, m) {
  $('.cal-mode', card).textContent = '· using ' + MODES[m.cal_mode];
  const problem = $('.cal-problem', card);
  problem.hidden = !m.cal_problem;
  problem.textContent = m.cal_problem || '';
  const key = JSON.stringify(m.cal);
  const body = $('.cal-table tbody', card);
  if (body.dataset.key === key) return;        // unchanged: don't redraw under the user's tap
  body.dataset.key = key;
  $('.cal-table', card).hidden = !m.cal.length;
  body.innerHTML = m.cal.map((p) => {
    const diff = p.model - p.measured;
    return `<tr><td>${p.nut_mm.toFixed(2)} mm</td><td>${p.measured.toFixed(1)} mm</td>` +
      `<td>${p.model.toFixed(1)} mm</td><td>${(diff >= 0 ? '+' : '') + diff.toFixed(1)}</td>` +
      `<td><button class="cal-del" data-steps="${p.steps}" title="Delete this point">✕</button></td></tr>`;
  }).join('');
}

// The travel bar: the shaded part is the allowed range, the marker is the nut. With
// free jog the nut may sit outside the range, so the scale stretches to show it.
function drawTravel(card, m) {
  const lo = Math.min(m.min, m.steps), hi = Math.max(m.max, m.steps), span = Math.max(1, hi - lo);
  const pct = (v) => ((v - lo) / span) * 100 + '%';
  const inside = $('.travel-in', card), pos = $('.travel-pos', card);
  inside.style.left = pct(m.min);
  inside.style.width = ((m.max - m.min) / span) * 100 + '%';
  pos.style.left = pct(m.steps);
  pos.classList.toggle('out', m.steps < m.min || m.steps > m.max);
  $('.lo', card).textContent = 'lower ' + m.min_mm.toFixed(2) + ' mm';
  $('.hi', card).textContent = 'upper ' + m.max_mm.toFixed(2) + ' mm';
}

function makeMotorCard(name, range) {
  const card = $('#motor-tpl').content.firstElementChild.cloneNode(true);
  $('.name', card).textContent = name;
  const input = $('.ext-input', card);
  input.min = range[0];
  input.max = range[1];
  input.placeholder = `${range[0]}–${range[1]} mm`;
  attachJog(card, name);
  const free = $('.free-jog', card);
  free.id = 'free-' + name;
  $('.jog-step', card).id = 'step-' + name;
  free.addEventListener('change', () => send(`limits ${name} ${free.checked ? 'off' : 'on'}`));
  const rev = $('.reverse', card);
  rev.id = 'reverse-' + name;
  rev.addEventListener('change', () => send(`reverse ${name} ${rev.checked ? 'on' : 'off'}`));
  $('.set-min', card).addEventListener('click', () => send(`setmin ${name}`));
  $('.set-max', card).addEventListener('click', () => send(`setmax ${name}`));
  $('.reset-lim', card).addEventListener('click', () => send(`resetlimits ${name}`));
  const calInput = $('.cal-input', card);
  calInput.id = 'cal-' + name;
  $('.cal-form', card).addEventListener('submit', (e) => {
    e.preventDefault();
    const v = parseFloat(calInput.value);
    if (Number.isFinite(v)) { send(`record ${name} ${v}`); calInput.value = ''; }
  });
  // Tap ✕ once to arm it, again to delete (no confirm() popup: phones can block those).
  $('.cal-table', card).addEventListener('click', (e) => {
    const b = e.target.closest('.cal-del');
    if (!b) return;
    if (!b.classList.contains('armed')) {
      card.querySelectorAll('.cal-del.armed').forEach((x) => { x.classList.remove('armed'); x.textContent = '✕'; });
      b.classList.add('armed');
      b.textContent = 'Delete?';
      return;
    }
    send(`uncal ${name} ${b.dataset.steps}`);
  });
  $('.goto', card).addEventListener('submit', (e) => {
    e.preventDefault();
    if (input.value) send(`ext ${name} ${input.value}`);
  });
  $('#motors').appendChild(card);
  return card;
}

document.querySelectorAll('[data-cmd]').forEach((b) =>
  b.addEventListener('click', () => send(b.dataset.cmd)));
$('#stop').addEventListener('click', () => { releaseHold(); send('stop'); });
attachJog(document.querySelector('[data-motor="both"]').parentElement, 'both');

$('#form').addEventListener('submit', (e) => {
  e.preventDefault();
  const input = $('#line');
  if (input.value.trim()) {
    history.push(input.value);
    historyPos = history.length;
  }
  send(input.value);
  input.value = '';
});

$('#line').addEventListener('keydown', (e) => {
  if (e.key === 'ArrowUp' && historyPos > 0) {
    e.target.value = history[--historyPos];
    e.preventDefault();
  } else if (e.key === 'ArrowDown' && historyPos < history.length) {
    historyPos++;
    e.target.value = history[historyPos] ?? '';
    e.preventDefault();
  }
});
