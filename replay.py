"""Render recorded air combat frames as an offline replay and a PNG preview."""

import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


RESULTS = {"win": "我方胜利", "loss": "对手胜利", "draw": "平局", "timeout": "超时"}
BLUE = "#59b6ff"
RED = "#ff838b"
BACKGROUND = "#101722"
PANEL = "#182331"
MAP = "#0d1926"
GRID = "#243748"
TEXT = "#edf5ff"
MUTED = "#9eb4c9"


HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>空战仿真 · MAPPO 对抗回放</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; background: #101722; color: #edf5ff;
    font: 15px/1.5 "Microsoft YaHei", "PingFang SC", system-ui, sans-serif; }
  main { max-width: 1140px; margin: auto; padding: 28px 32px 40px; }
  header { display: flex; justify-content: space-between; align-items: center;
    gap: 18px; margin-bottom: 22px; flex-wrap: wrap; }
  h1 { font-size: clamp(24px, 4vw, 32px); margin: 0 0 6px; letter-spacing: .03em; }
  .subtitle, .muted { color: #9eb4c9; }
  .result { padding: 10px 18px; background: #182331; border: 1px solid #35475c;
    border-radius: 8px; text-align: right; }
  .result strong { display: block; font-size: 18px; }
  .layout { display: grid; grid-template-columns: minmax(0, 1fr) 320px; gap: 20px; align-items: start; }
  .field, .card { background: #182331; border: 1px solid #304154; border-radius: 12px; }
  .field { padding: 16px; }
  .field-header { display: flex; justify-content: space-between; align-items: center; gap: 12px; padding: 0 2px 14px; }
  .field-header strong, h2 { font-size: 16px; margin: 0; }
  #frame { font-variant-numeric: tabular-nums; color: #bfddf5; white-space: nowrap; }
  canvas { display: block; width: 100%; aspect-ratio: 1; border-radius: 6px; }
  .controls { display: flex; align-items: center; flex-wrap: wrap; gap: 10px; padding: 18px 2px 3px; }
  button, select { font: inherit; color: #edf5ff; background: #233449;
    border: 1px solid #435b71; border-radius: 6px; padding: 8px 13px; cursor: pointer; }
  button:hover, select:hover { background: #304a64; }
  button:focus-visible, select:focus-visible, input:focus-visible { outline: 2px solid #59b6ff; outline-offset: 3px; }
  #play { font-weight: bold; background: #59b6ff; border-color: #59b6ff; color: #102136; }
  #play:hover { background: #9bd6ff; }
  input[type=range] { min-width: 80px; flex: 1 1 170px; accent-color: #59b6ff; cursor: pointer; }
  .side { display: grid; gap: 14px; }
  .card { padding: 17px 18px; }
  .team { display: grid; grid-template-columns: 1fr auto; gap: 7px; align-items: center; }
  .team-name { font-weight: bold; font-size: 17px; }
  .blue { color: #59b6ff; } .red { color: #ff838b; }
  .live { font-size: 31px; font-variant-numeric: tabular-nums; line-height: 1.2; }
  .bar { background: #2a394a; height: 6px; border-radius: 3px; grid-column: 1 / -1; overflow: hidden; }
  .bar i { display: block; height: 100%; background: currentColor; border-radius: 3px; transition: width .15s; }
  .legend { display: grid; grid-template-columns: 24px 1fr; gap: 9px 7px; align-items: center; margin-top: 15px; }
  .line { width: 23px; height: 0; border-top: 2px solid #9eb4c9; }
  .dot { width: 9px; height: 9px; border: 1.5px solid #9eb4c9; border-radius: 50%; justify-self: center; }
  .arrow { width: 19px; height: 19px; background: #9eb4c9; justify-self: center;
    clip-path: polygon(50% 0, 100% 100%, 50% 75%, 0 100%); }
  .note { font-size: 13px; color: #9eb4c9; margin: 15px 0 0; }
  .chart { margin-top: 13px; }
  #counts { aspect-ratio: 2.2; }
  footer { margin-top: 16px; color: #9eb4c9; font-size: 12px; }
  @media(min-width: 801px) {
    #battle { width: min(100%, max(420px, calc(100vh - 280px))); margin: auto; }
  }
  @media(max-width: 800px) { main { padding: 18px 12px 25px; }
    .layout { grid-template-columns: 1fr; } .side { grid-template-columns: repeat(auto-fit, minmax(230px,1fr)); }
    .field { padding: 10px; } }
</style>
</head>
<body><main>
<header>
  <div><h1>空战仿真 · 对抗回放</h1><div class="subtitle" id="subtitle"></div></div>
  <div class="result"><span class="muted">记录结局</span><strong id="result"></strong></div>
</header>
<div class="layout">
  <section class="field">
    <div class="field-header"><strong>仿真战场</strong><span id="frame"></span></div>
    <canvas id="battle" aria-label="飞机位置与轨迹图"></canvas>
    <div class="controls">
      <button id="play" type="button">播放</button>
      <button id="restart" type="button">重播</button>
      <label for="speed" class="muted">速度</label>
      <select id="speed"><option value="5">0.5×</option><option value="10" selected>1×</option>
        <option value="20">2×</option><option value="40">4×</option></select>
      <input type="range" id="seek" min="0" step="1" aria-label="回放进度">
    </div>
  </section>
  <aside class="side">
    <section class="card team blue">
      <div><div class="team-name">蓝方 · MAPPO</div><div class="muted">当前存活</div></div>
      <div class="live" id="blueLive"></div><div class="bar"><i id="blueBar"></i></div>
    </section>
    <section class="card team red">
      <div><div class="team-name">红方 · L3</div><div class="muted">当前存活</div></div>
      <div class="live" id="redLive"></div><div class="bar"><i id="redBar"></i></div>
    </section>
    <section class="card">
      <h2>存活数量变化</h2>
      <div class="chart"><canvas id="counts" aria-label="随帧变化的双方存活数量"></canvas></div>
    </section>
    <section class="card">
      <h2>战场图例</h2>
      <div class="legend">
        <span class="arrow"></span><span>飞机位置与当前航向</span>
        <span class="line"></span><span>截至当前帧的历史轨迹</span>
        <span class="dot"></span><span>已离开记录的最后位置</span>
      </div>
      <p class="note">坐标为归一化位置，向上为北，向右为东。时间以仿真帧计。仅显示已记录的位置和存活状态。</p>
    </section>
  </aside>
</div>
<footer>真实仿真数据 · 本地离线回放 · 播放倍率仅影响展示速度</footer>
</main>
<script>
const record = __DATA__;
const results = __RESULTS__;
const frames = record.frames;
const total = frames.length;
const teamSize = record.n;
const blue = '#59b6ff', red = '#ff838b';
const $ = id => document.getElementById(id);
const battle = $('battle'), chart = $('counts'), slider = $('seek');
const tracks = new Map();
const counts = [];
frames.forEach((frame, index) => {
  let b = 0;
  frame.forEach(p => {
    if (p.id <= teamSize) b++;
    if (!tracks.has(p.id)) tracks.set(p.id, []);
    tracks.get(p.id).push({...p, index});
  });
  counts.push([b, frame.length - b]);
});
$('subtitle').textContent = teamSize + ' 对 ' + teamSize + ' · MAPPO vs L3 · 随机种子 ' + record.seed;
$('result').textContent = results[record.result] || record.result;
slider.max = total - 1;
let current = 0;
let playing = false;
let lastTime = 0;
let queued = 0;
const color = id => id <= teamSize ? blue : red;

function fit(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  return {ctx, w, h};
}

function drawBattle() {
  const {ctx, w, h} = fit(battle);
  if (!w || !h) return;
  const pad = Math.max(35, w * .07);
  const span = Math.min(w, h) - pad * 2;
  const xOf = x => pad + span * x;
  const yOf = y => pad + span * (1 - y);
  ctx.fillStyle = '#0d1926'; ctx.fillRect(0, 0, w, h);
  ctx.font = '11px system-ui, sans-serif'; ctx.textAlign = 'center';
  ctx.lineWidth = 1;
  for (let i = 0; i <= 5; i++) {
    const v = i / 5, x = xOf(v), y = yOf(v);
    ctx.strokeStyle = '#243748'; ctx.beginPath();
    ctx.moveTo(x, pad); ctx.lineTo(x, pad + span);
    ctx.moveTo(pad, y); ctx.lineTo(pad + span, y); ctx.stroke();
    ctx.fillStyle = '#9eb4c9'; ctx.fillText(v.toFixed(1), x, pad + span + 18);
    ctx.textAlign = 'right'; ctx.fillText(v.toFixed(1), pad - 7, y + 4); ctx.textAlign = 'center';
  }
  ctx.strokeStyle = '#577188'; ctx.strokeRect(pad, pad, span, span);
  ctx.fillStyle = '#9eb4c9'; ctx.textAlign = 'left'; ctx.fillText('北 ↑', pad, pad - 12);
  ctx.textAlign = 'right'; ctx.fillText('东 →', pad + span, pad + span + 32);
  const alive = new Map(frames[current].map(p => [p.id, p]));
  ctx.save(); ctx.beginPath(); ctx.rect(pad - 15, pad - 15, span + 30, span + 30); ctx.clip();
  for (const [id, points] of tracks) {
    let previous = null;
    ctx.strokeStyle = color(id); ctx.globalAlpha = alive.has(id) ? .62 : .33;
    ctx.lineWidth = 1.65; ctx.lineJoin = 'round'; ctx.lineCap = 'round'; ctx.beginPath();
    for (const p of points) {
      if (p.index > current) break;
      const x = xOf(p.x), y = yOf(p.y);
      if (previous && p.index === previous.index + 1) ctx.lineTo(x, y);
      else ctx.moveTo(x, y);
      previous = p;
    }
    ctx.stroke(); ctx.globalAlpha = 1;
    if (previous && !alive.has(id)) {
      ctx.beginPath(); ctx.arc(xOf(previous.x), yOf(previous.y), 3.8, 0, Math.PI * 2);
      ctx.strokeStyle = color(id); ctx.lineWidth = 1.4; ctx.stroke();
    }
  }
  ctx.restore();
  const radius = Math.max(7, Math.min(11, w / 65));
  for (const p of frames[current]) {
    const x = xOf(p.x), y = yOf(p.y);
    ctx.save(); ctx.translate(x, y); ctx.rotate(p.heading * Math.PI / 180);
    ctx.fillStyle = color(p.id); ctx.strokeStyle = '#0d1926'; ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(0, -radius); ctx.lineTo(radius * .65, radius * .7);
    ctx.lineTo(0, radius * .37); ctx.lineTo(-radius * .65, radius * .7);
    ctx.closePath(); ctx.fill(); ctx.stroke(); ctx.restore();
    ctx.font = 'bold 11px system-ui, sans-serif'; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
    ctx.strokeStyle = '#0d1926'; ctx.lineWidth = 3; ctx.strokeText(String(p.id), x + radius + 3, y);
    ctx.fillStyle = color(p.id); ctx.fillText(String(p.id), x + radius + 3, y);
  }
  ctx.textBaseline = 'alphabetic';
}

function drawChart() {
  const {ctx, w, h} = fit(chart);
  if (!w || !h) return;
  const left = 25, right = w - 8, top = 12, bottom = h - 23;
  const x = i => left + (right - left) * i / Math.max(1, total - 1);
  const y = n => bottom - (bottom - top) * n / Math.max(1, teamSize);
  ctx.clearRect(0, 0, w, h);
  ctx.font = '10px system-ui, sans-serif'; ctx.fillStyle = '#9eb4c9'; ctx.textAlign = 'right';
  ctx.lineWidth = 1;
  for (const n of new Set([0, Math.floor(teamSize/2), teamSize])) {
    ctx.fillText(n, left - 6, y(n) + 3);
    ctx.strokeStyle = '#34475a'; ctx.beginPath(); ctx.moveTo(left, y(n)); ctx.lineTo(right, y(n)); ctx.stroke();
  }
  for (let team = 0; team < 2; team++) {
    ctx.strokeStyle = team === 0 ? blue : red;
    ctx.lineWidth = team === 0 ? 4 : 1.8; ctx.beginPath(); ctx.moveTo(x(0), y(counts[0][team]));
    for (let i = 1; i <= current; i++) {
      ctx.lineTo(x(i), y(counts[i - 1][team])); ctx.lineTo(x(i), y(counts[i][team]));
    }
    ctx.stroke(); ctx.fillStyle = ctx.strokeStyle;
    ctx.beginPath(); ctx.arc(x(current), y(counts[current][team]), team === 0 ? 4 : 2.5, 0, Math.PI * 2); ctx.fill();
  }
  ctx.strokeStyle = '#9eb4c9'; ctx.lineWidth = 1; ctx.setLineDash([3, 4]);
  ctx.beginPath(); ctx.moveTo(x(current), top); ctx.lineTo(x(current), bottom); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = '#9eb4c9'; ctx.textAlign = 'left'; ctx.fillText('0', left, h - 5);
  ctx.textAlign = 'right'; ctx.fillText((total - 1) + ' 帧', right, h - 5);
}

function render() {
  slider.value = current;
  $('frame').textContent = '第 ' + current + ' / ' + (total - 1) + ' 帧';
  const [b, r] = counts[current];
  $('blueLive').textContent = b + '/' + teamSize;
  $('redLive').textContent = r + '/' + teamSize;
  $('blueBar').style.width = (100 * b / teamSize) + '%';
  $('redBar').style.width = (100 * r / teamSize) + '%';
  drawBattle(); drawChart();
}
function stop() { playing = false; $('play').textContent = '播放'; cancelAnimationFrame(queued); }
function tick(now) {
  if (!playing) return;
  const interval = 1000 / Number($('speed').value);
  const advance = Math.floor((now - lastTime) / interval);
  if (advance > 0) {
    lastTime += advance * interval;
    current = Math.min(total - 1, current + advance);
    render();
    if (current === total - 1) { stop(); return; }
  }
  queued = requestAnimationFrame(tick);
}
function play() {
  if (current === total - 1) { current = 0; render(); }
  if (total < 2) return;
  playing = true; $('play').textContent = '暂停';
  lastTime = performance.now(); queued = requestAnimationFrame(tick);
}
$('play').addEventListener('click', () => playing ? stop() : play());
$('restart').addEventListener('click', () => { stop(); current = 0; render(); play(); });
slider.addEventListener('input', () => { stop(); current = Number(slider.value); render(); });
$('speed').addEventListener('change', () => { lastTime = performance.now(); });
new ResizeObserver(render).observe(battle);
new ResizeObserver(render).observe(chart);
render();
</script></body></html>
"""


def get_font(size, bold=False):
    font_dir = Path("C:/Windows/Fonts")
    candidates = [
        font_dir / ("msyhbd.ttc" if bold else "msyh.ttc"),
        font_dir / "simhei.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(str(candidate), size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def render_preview(data, output):
    """Plot the entire recorded trajectory with final positions and live counts."""
    frames, n = data["frames"], data["n"]
    result = RESULTS.get(data["result"], data["result"])
    final = {p["id"]: p for p in frames[-1]}
    tracks = {}
    counts = []
    for index, frame in enumerate(frames):
        blue_alive = sum(p["id"] <= n for p in frame)
        counts.append((blue_alive, len(frame) - blue_alive))
        for p in frame:
            tracks.setdefault(p["id"], []).append((index, p))

    image = Image.new("RGB", (1440, 960), BACKGROUND)
    draw = ImageDraw.Draw(image)
    font_cache = {}

    def label(x, y, value, size=20, color=TEXT, bold=False, anchor="lt"):
        key = (size, bold)
        if key not in font_cache:
            font_cache[key] = get_font(size, bold)
        draw.text((x, y), str(value), fill=color, font=font_cache[key], anchor=anchor)

    def card(box):
        draw.rounded_rectangle(box, radius=12, fill=PANEL, outline="#304154", width=2)

    def color_for(plane_id):
        return BLUE if plane_id <= n else RED

    def dim(color, alpha):
        rgb = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
        base = [int(MAP[i:i + 2], 16) for i in (1, 3, 5)]
        return tuple(round(a * alpha + b * (1 - alpha)) for a, b in zip(rgb, base))

    label(42, 34, "空战仿真 · 对抗轨迹", 34, bold=True)
    label(44, 83, f"{n} 对 {n}  ·  MAPPO vs L3  ·  随机种子 {data['seed']}", 20, MUTED)
    card((1130, 32, 1398, 112))
    label(1150, 47, "记录结局", 16, MUTED)
    label(1150, 72, result, 25, bold=True)

    card((42, 135, 935, 914))
    label(66, 158, "全程轨迹与最终位置", 24, bold=True)
    label(910, 161, f"第 {len(frames) - 1} 帧", 20, MUTED, anchor="rt")
    draw.rounded_rectangle((65, 196, 912, 891), radius=8, fill=MAP)
    left, top, span = 173, 230, 610

    def point(p):
        return left + span * p["x"], top + span * (1 - p["y"])

    for i in range(6):
        value = i / 5
        x = left + span * value
        y = top + span * (1 - value)
        draw.line((x, top, x, top + span), fill=GRID, width=1)
        draw.line((left, y, left + span, y), fill=GRID, width=1)
        label(x, top + span + 10, f"{value:.1f}", 15, MUTED, anchor="mt")
        label(left - 13, y, f"{value:.1f}", 15, MUTED, anchor="rm")
    draw.rectangle((left, top, left + span, top + span), outline="#577188", width=2)
    label(left, top - 25, "北 ↑", 16, MUTED)
    label(left + span, top + span + 34, "东 →", 15, MUTED, anchor="rt")

    for plane_id, history in tracks.items():
        trail_color = dim(color_for(plane_id), 0.7 if plane_id in final else 0.43)
        for (i, a), (j, b) in zip(history[:-1], history[1:]):
            if j == i + 1:
                draw.line([point(a), point(b)], fill=trail_color, width=2)
        if plane_id not in final:
            x, y = point(history[-1][1])
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), outline=color_for(plane_id), width=2)

    for plane_id, p in final.items():
        x, y = point(p)
        angle = math.radians(p["heading"])
        cos, sin = math.cos(angle), math.sin(angle)
        vertices = [(0, -12), (8, 8), (0, 4), (-8, 8)]
        arrow = [(x + a * cos - b * sin, y + a * sin + b * cos) for a, b in vertices]
        draw.polygon(arrow, fill=color_for(plane_id), outline=MAP, width=1)
        draw.text((x + 13, y - 9), str(plane_id), font=get_font(16, True),
                  fill=color_for(plane_id), stroke_width=2, stroke_fill=MAP)

    for y, title, color, live in [
        (135, "蓝方 · MAPPO", BLUE, counts[-1][0]),
        (253, "红方 · L3", RED, counts[-1][1]),
    ]:
        card((955, y, 1398, y + 104))
        label(978, y + 20, title, 23, color, True)
        label(978, y + 59, "最终存活", 17, MUTED)
        label(1375, y + 18, f"{live}/{n}", 34, color, True, "rt")
        draw.rounded_rectangle((1110, y + 74, 1375, y + 82), radius=4, fill="#2a394a")
        if live:
            draw.rounded_rectangle((1110, y + 74, 1110 + 265 * live / n, y + 82),
                                   radius=4, fill=color)

    card((955, 371, 1398, 628))
    label(978, 390, "存活数量变化", 22, bold=True)
    chart_left, chart_right, chart_top, chart_bottom = 1008, 1370, 444, 581

    def chart_x(i):
        return chart_left + (chart_right - chart_left) * i / max(1, len(frames) - 1)

    def chart_y(live):
        return chart_bottom - (chart_bottom - chart_top) * live / max(1, n)

    for live in sorted({0, n // 2, n}):
        y = chart_y(live)
        draw.line((chart_left, y, chart_right, y), fill="#34475a", width=1)
        label(chart_left - 10, y, live, 14, MUTED, anchor="rm")
    for team, color in enumerate([BLUE, RED]):
        steps = [(chart_x(0), chart_y(counts[0][team]))]
        for i in range(1, len(counts)):
            steps += [(chart_x(i), chart_y(counts[i - 1][team])),
                      (chart_x(i), chart_y(counts[i][team]))]
        if len(steps) > 1:
            draw.line(steps, fill=color, width=5 if team == 0 else 2)
        x, y = steps[-1]
        radius = 5 if team == 0 else 3
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    label(chart_left, chart_bottom + 12, "0", 15, MUTED)
    label(chart_right, chart_bottom + 12, f"{len(frames) - 1} 帧", 15, MUTED, anchor="rt")

    card((955, 643, 1398, 914))
    label(978, 665, "战场图例", 22, bold=True)
    draw.polygon([(994, 704), (1004, 728), (994, 722), (984, 728)], fill=MUTED)
    label(1020, 707, "飞机位置与最终航向", 18)
    draw.line((981, 754, 1007, 754), fill=MUTED, width=2)
    label(1020, 745, "全过程历史轨迹", 18)
    draw.ellipse((988, 785, 1000, 797), outline=MUTED, width=2)
    label(1020, 783, "已离开记录的最后位置", 18)
    label(978, 830, "坐标为归一化位置，时间以仿真帧计。", 17, MUTED)
    label(978, 861, "仅显示已记录的位置和存活状态。", 17, MUTED)

    label(44, 937, "真实仿真数据 · 全程静态预览 · 轨迹颜色表示所属阵营", 14, MUTED)
    image.save(output)


def main():
    parser = argparse.ArgumentParser(description="生成空战离线交互回放及预览图")
    parser.add_argument("record", type=Path, help="replay.json 轨迹记录")
    args = parser.parse_args()
    with args.record.open(encoding="utf-8") as file:
        data = json.load(file)
    if not data["frames"] or data["n"] <= 0:
        parser.error("轨迹记录不能为空，队伍规模须为正数")
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    html = HTML.replace("__DATA__", encoded).replace("__RESULTS__", json.dumps(RESULTS, ensure_ascii=False))
    html_path = args.record.with_suffix(".html")
    png_path = args.record.with_suffix(".png")
    html_path.write_text(html, encoding="utf-8")
    render_preview(data, png_path)
    print(f"HTML: {html_path}")
    print(f"PNG:  {png_path}")


if __name__ == "__main__":
    main()
