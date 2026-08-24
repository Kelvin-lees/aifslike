#!/usr/bin/env python3
"""Generate a local progress-monitoring wiki for the Regional AIFS + 4D-Var project.

Dependencies:
  Runtime:
    - Python 3.9+
  Python packages:
    - optional: numpy and xarray for Zarr time-range inspection
  External commands:
    - du, ps, and git
  Suggested environment modules:
    - none for the local macOS workflow
  Preflight checks:
    - python3 --version
    - command -v du && command -v ps && command -v git
    - python3 -c "import numpy, xarray"  # optional Zarr metadata support
  Example:
    - python3 scripts/build_wiki.py

Scans the project directory and writes a self-contained dashboard:

    wiki/index.html   - human-readable status dashboard (open in a browser)
    wiki/status.json  - raw scan data (for diffing / other tooling)

Re-run any time to refresh (data downloads, training, and outputs change):

    python3 scripts/build_wiki.py

Optional xarray is used to read zarr time ranges; the script degrades gracefully
if xarray is missing.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WIKI = ROOT / "wiki"
THREE_YEAR_BASELINE = ROOT / "artifacts" / "three_year_20k"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def human_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.0f} {unit}" if unit in ("B", "KB") else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def dir_size(path: Path) -> int:
    """Fast directory size via `du -sk`, falling back to os.walk."""
    try:
        out = subprocess.run(
            ["du", "-sk", str(path)], capture_output=True, text=True, check=True
        ).stdout
        return int(out.split()[0]) * 1024
    except Exception:
        total = 0
        for dirpath, _, files in os.walk(path):
            for f in files:
                try:
                    total += (Path(dirpath) / f).stat().st_size
                except OSError:
                    pass
        return total


def mtime(path: Path) -> str:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    except OSError:
        return "-"


def zarr_time_range(path: Path) -> dict | None:
    """Return {start, end, steps, step_hours} for a zarr, using xarray if available."""
    try:
        import numpy as np
        import xarray as xr
    except ImportError:
        return None
    try:
        ds = xr.open_zarr(path)
        t = ds["time"].values
        if len(t) == 0:
            return None
        info = {
            "start": str(np.datetime_as_string(t[0], unit="h")),
            "end": str(np.datetime_as_string(t[-1], unit="h")),
            "steps": int(len(t)),
            "step_hours": None,
        }
        if len(t) > 1:
            diffs = np.diff(t)
            pos = diffs[diffs > np.timedelta64(0)]
            native = pos.min() if pos.size else diffs.min()
            info["step_hours"] = float(native / np.timedelta64(1, "h"))
        return info
    except Exception:
        return None


def running_processes() -> list[str]:
    try:
        out = subprocess.run(["ps", "aux"], capture_output=True, text=True).stdout
    except Exception:
        return []
    hits = []
    for line in out.splitlines():
        if re.search(r"download_era5|train_real|forecast_real|forecast_metrics|assimilate_real", line) \
                and "grep" not in line and "build_wiki" not in line:
            cols = line.split(None, 10)
            if len(cols) >= 11:
                hits.append(f"PID {cols[1]}  {cols[10][:90]}")
    return hits


def git_status() -> dict:
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "status", "--short"], capture_output=True, text=True
        ).stdout.splitlines()
    except Exception:
        return {"modified": [], "untracked": []}
    modified, untracked = [], []
    for line in out:
        if line.startswith("??"):
            untracked.append(line[3:])
        elif line.strip():
            modified.append(line[3:])
    return {"modified": modified, "untracked": untracked}


def parse_loss_curve(log_path: Path) -> list[tuple[int, float]]:
    if not log_path.exists():
        return []
    pts = []
    for m in re.finditer(r"step=(\d+)\s+loss=([\d.eE+-]+)", log_path.read_text(errors="ignore")):
        try:
            pts.append((int(m.group(1)), float(m.group(2))))
        except ValueError:
            pass
    return pts


# --------------------------------------------------------------------------- #
# scan
# --------------------------------------------------------------------------- #
@dataclass
class Scan:
    generated: str = ""
    datasets: list[dict] = field(default_factory=list)
    raw_downloads: list[dict] = field(default_factory=list)
    checkpoints: list[dict] = field(default_factory=list)
    analyses: list[dict] = field(default_factory=list)
    forecasts: list[str] = field(default_factory=list)
    logs: list[dict] = field(default_factory=list)
    loss_curve: list[list] = field(default_factory=list)
    processes: list[str] = field(default_factory=list)
    git: dict = field(default_factory=dict)
    milestones: list[dict] = field(default_factory=list)


def scan() -> Scan:
    s = Scan(generated=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    # processed analysis zarr datasets
    for p in sorted(ROOT.glob("*.zarr")):
        s.datasets.append(
            {
                "name": p.name,
                "size": human_size(dir_size(p)),
                "mtime": mtime(p),
                "time": zarr_time_range(p),
            }
        )

    # raw ERA5 download dirs
    for p in sorted(ROOT.glob("era5_1h*")):
        if p.is_dir():
            nc = len(list(p.glob("*.nc")))
            s.raw_downloads.append(
                {"name": p.name, "size": human_size(dir_size(p)), "parts": nc, "mtime": mtime(p)}
            )

    # checkpoints (model weights) vs analyses (4D-Var output) by size heuristic + name
    for p in sorted(ROOT.glob("*.pt")):
        entry = {"name": p.name, "size": human_size(p.stat().st_size), "mtime": mtime(p)}
        if p.name.startswith("analysis"):
            s.analyses.append(entry)
        else:
            s.checkpoints.append(entry)
    for p in sorted(ROOT.glob("*.npz")):
        s.analyses.append({"name": p.name, "size": human_size(p.stat().st_size), "mtime": mtime(p)})

    # forecast output images
    fdir = ROOT / "forecasts"
    if fdir.is_dir():
        s.forecasts = sorted(x.name for x in fdir.glob("*.png"))

    # logs
    for p in sorted(ROOT.glob("*.log")):
        try:
            tail = p.read_text(errors="ignore").splitlines()[-1:]
        except OSError:
            tail = []
        s.logs.append(
            {"name": p.name, "size": human_size(p.stat().st_size), "tail": tail[0] if tail else ""}
        )

    train_log = next(
        (
            p
            for p in (THREE_YEAR_BASELINE / "training.log", ROOT / "train_5k.log")
            if p.exists()
        ),
        ROOT / "train_5k.log",
    )
    s.loss_curve = [list(x) for x in parse_loss_curve(train_log)]
    s.processes = running_processes()
    s.git = git_status()
    s.milestones = derive_milestones()
    return s


def exists(*names: str) -> bool:
    return any((ROOT / n).exists() for n in names)


def file_contains(path: Path, needle: str) -> bool:
    try:
        return needle in path.read_text(errors="ignore")
    except OSError:
        return False


def derive_milestones() -> list[dict]:
    """Auto-detected progress checklist. status in {done, partial, pending, todo}."""
    def has(*names: str) -> bool:
        return exists(*names)

    def zdone(z: dict | None, full: int) -> str:
        if not z:
            return "pending"
        return "done" if z["steps"] >= full else "partial"

    z2024 = zarr_time_range(ROOT / "east_asia_1h_2024.zarr")
    z2025 = zarr_time_range(ROOT / "east_asia_1h_2025.zarr")
    # 2026-01..08 now lives in one store; the per-period zarr (…_05, …_0104,
    # …_0607) were merged into it and removed.
    z2026 = zarr_time_range(ROOT / "east_asia_1h_2026.zarr")
    train_py = ROOT / "src/kim_da/experiments/train_real.py"
    baseline_checkpoint = THREE_YEAR_BASELINE / "checkpoint.pt"
    in_sample_log = THREE_YEAR_BASELINE / "validation_in_sample.log"
    heldout_log = THREE_YEAR_BASELINE / "validation_heldout_2026_05.log"

    m = [
        ("ERA5 2023 다운로드 + zarr",
         "done" if has("east_asia_1h_2023.zarr", "east_asia_1h.zarr") else "pending",
         "east_asia_1h_2023.zarr (8760h)"),
        ("ERA5 2024 다운로드 + zarr", zdone(z2024, 8784),
         f"{z2024['start']}~{z2024['end']} ({z2024['steps']}h)" if z2024 else "미발견"),
        ("ERA5 2025 다운로드 + zarr", zdone(z2025, 8760),
         f"{z2025['start']}~{z2025['end']} ({z2025['steps']}h)" if z2025 else "미발견"),
        ("ERA5 2026 (1~8월) 다운로드 + zarr", zdone(z2026, 5480),
         f"{z2026['start']}~{z2026['end']} ({z2026['steps']}h) · ERA5T" if z2026 else "미발견"),
        ("다중연도 zarr 로더 (시간 gap 필터)",
         "done" if file_contains(ROOT / "src/kim_da/real_world/dataset.py", "valid_starts") else "pending",
         "AnalysisDataset 다중경로 · 26304h 연속(갭0)"),
        ("grid-mesh AIFS 아키텍처",
         "done" if file_contains(ROOT / "src/kim_da/graph.py", "GraphDefinition") else "pending",
         "explicit edge_index/edge_attr + bipartite graph mapper"),
        ("주기적 체크포인트 저장 (train_real)",
         "done" if file_contains(train_py, "checkpoint_every") else "pending",
         "2500 step마다 _step*.pt (resume용 step 기록)"),
        ("3개년(23–25) 20k-step 학습",
         "done" if baseline_checkpoint.exists() else "pending",
         "artifacts/three_year_20k/checkpoint.pt (legacy baseline)"),
        ("4계절 in-sample 검증 (수평장+시계열)",
         "done" if in_sample_log.exists() else "pending",
         "artifacts/three_year_20k/validation_in_sample.log"),
        ("2026-05 held-out(out-of-sample) 검증",
         "done" if heldout_log.exists() else "pending",
         "3개 독립 사례; skill 판정에는 baseline/사례 수 보강 필요"),
        ("5000-step 모델 학습 (구 dilated)",
         "done" if has("real_aifs_5k.pt") else "pending", "real_aifs_5k.pt"),
        ("4D-Var 동화 데모", "done" if has("analysis_5k.pt") else "pending", "analysis_5k.pt"),
        ("위성궤도 OSE (orbit)",
         "done" if has("analysis_orbit.pt", "obs_orbit.npz") else "pending", "orbit 모듈 + 분석장"),
        ("held-out 4계절 확장 (2026 여름/가을/겨울)", "todo", "추가 다운로드 대기"),
        ("explicit graph baseline 비교", "todo", "persistence · legacy · explicit GNN 동일 split 비교"),
    ]
    return [{"label": a, "status": b, "note": c} for a, b, c in m]


# --------------------------------------------------------------------------- #
# render
# --------------------------------------------------------------------------- #
BADGE = {
    "done": ("✅", "#1a7f37", "완료"),
    "partial": ("🔶", "#bf8700", "부분"),
    "running": ("🔄", "#0969da", "진행중"),
    "pending": ("⬜", "#6e7781", "대기"),
    "todo": ("⬜", "#6e7781", "예정"),
}


def loss_sparkline(points: list[list]) -> str:
    if len(points) < 2:
        return "<span class='muted'>학습 로그 없음</span>"
    import math
    steps = [p[0] for p in points]
    losses = [p[1] for p in points]
    w, h, pad = 480, 90, 6
    lo = [math.log10(max(v, 1e-9)) for v in losses]
    lmin, lmax = min(lo), max(lo)
    smin, smax = min(steps), max(steps)
    span_l = (lmax - lmin) or 1.0
    span_s = (smax - smin) or 1.0
    coords = []
    for st, lv in zip(steps, lo):
        x = pad + (st - smin) / span_s * (w - 2 * pad)
        y = pad + (lmax - lv) / span_l * (h - 2 * pad)
        coords.append(f"{x:.1f},{y:.1f}")
    pts = " ".join(coords)
    return (
        f"<svg viewBox='0 0 {w} {h}' class='spark' preserveAspectRatio='none'>"
        f"<polyline fill='none' stroke='#0969da' stroke-width='1.5' points='{pts}'/>"
        f"</svg>"
        f"<div class='muted'>step {smin}→{smax}, loss {losses[0]:.4f} → {losses[-1]:.4f}"
        f" (log scale)</div>"
    )


def render_html(s: Scan) -> str:
    def badge(status: str) -> str:
        icon, color, label = BADGE.get(status, BADGE["pending"])
        return f"<span class='badge' style='background:{color}'>{icon} {label}</span>"

    # milestones
    mrows = "".join(
        f"<tr><td>{badge(m['status'])}</td><td>{escape(m['label'])}</td>"
        f"<td class='muted'>{escape(m['note'])}</td></tr>"
        for m in s.milestones
    )

    # datasets
    drows = ""
    for d in s.datasets:
        t = d["time"]
        if t:
            step = f"{t['step_hours']:g}h" if t["step_hours"] else "-"
            cov = f"{t['start']} → {t['end']}<br><span class='muted'>{t['steps']} steps · {step}</span>"
        else:
            cov = "<span class='muted'>-</span>"
        drows += (
            f"<tr><td><code>{escape(d['name'])}</code></td><td>{d['size']}</td>"
            f"<td>{cov}</td><td class='muted'>{d['mtime']}</td></tr>"
        )

    rrows = "".join(
        f"<tr><td><code>{escape(r['name'])}</code></td><td>{r['size']}</td>"
        f"<td>{r['parts']} parts</td><td class='muted'>{r['mtime']}</td></tr>"
        for r in s.raw_downloads
    )

    crows = "".join(
        f"<tr><td><code>{escape(c['name'])}</code></td><td>{c['size']}</td>"
        f"<td class='muted'>{c['mtime']}</td></tr>"
        for c in s.checkpoints + s.analyses
    )

    # forecast gallery (relative to wiki/index.html -> ../forecasts/)
    gallery = "".join(
        f"<figure><a href='../forecasts/{escape(f)}' target='_blank'>"
        f"<img loading='lazy' src='../forecasts/{escape(f)}'></a>"
        f"<figcaption>{escape(f)}</figcaption></figure>"
        for f in s.forecasts
    ) or "<span class='muted'>forecasts/ 산출물 없음</span>"

    # logs
    lrows = "".join(
        f"<tr><td><code>{escape(l['name'])}</code></td><td>{l['size']}</td>"
        f"<td class='mono muted'>{escape(l['tail'][:120])}</td></tr>"
        for l in s.logs
    )

    procs = (
        "".join(f"<li class='mono'>{escape(p)}</li>" for p in s.processes)
        if s.processes
        else "<li class='muted'>실행 중인 다운로드/학습 프로세스 없음</li>"
    )

    git_n = len(s.git.get("modified", [])) + len(s.git.get("untracked", []))
    git_list = "".join(
        f"<li class='mono'><span class='gm'>M</span> {escape(x)}</li>" for x in s.git.get("modified", [])
    ) + "".join(
        f"<li class='mono'><span class='gu'>?</span> {escape(x)}</li>" for x in s.git.get("untracked", [])
    )

    done = sum(1 for m in s.milestones if m["status"] == "done")
    total = len(s.milestones)
    pct = int(done / total * 100) if total else 0

    return f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Regional AIFS + 4D-Var · 진행 대시보드</title>
<style>
 :root {{ --bg:#0d1117; --card:#161b22; --line:#30363d; --fg:#e6edf3; --muted:#8b949e; }}
 * {{ box-sizing:border-box; }}
 body {{ margin:0; font-family:-apple-system,'Helvetica Neue',sans-serif; background:var(--bg); color:var(--fg); }}
 header {{ padding:24px 32px; border-bottom:1px solid var(--line); }}
 h1 {{ margin:0 0 4px; font-size:20px; }}
 .sub {{ color:var(--muted); font-size:13px; }}
 main {{ max-width:1080px; margin:0 auto; padding:24px 32px 64px; }}
 section {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:18px 20px; margin:18px 0; }}
 h2 {{ font-size:15px; margin:0 0 14px; letter-spacing:.3px; }}
 table {{ width:100%; border-collapse:collapse; font-size:13px; }}
 td,th {{ text-align:left; padding:7px 8px; border-bottom:1px solid var(--line); vertical-align:top; }}
 tr:last-child td {{ border-bottom:none; }}
 code {{ background:#1f2630; padding:1px 6px; border-radius:5px; font-size:12px; }}
 .muted {{ color:var(--muted); }}
 .mono {{ font-family:ui-monospace,Menlo,monospace; font-size:12px; }}
 .badge {{ color:#fff; padding:2px 8px; border-radius:20px; font-size:12px; white-space:nowrap; }}
 .bar {{ height:10px; background:#21262d; border-radius:6px; overflow:hidden; margin:6px 0 2px; }}
 .bar>i {{ display:block; height:100%; background:linear-gradient(90deg,#1a7f37,#2ea043); width:{pct}%; }}
 .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(220px,1fr)); gap:14px; }}
 figure {{ margin:0; background:#0d1117; border:1px solid var(--line); border-radius:8px; overflow:hidden; }}
 figure img {{ width:100%; display:block; background:#fff; }}
 figcaption {{ font-size:11px; color:var(--muted); padding:6px 8px; word-break:break-all; }}
 ul {{ margin:0; padding-left:18px; }} li {{ margin:3px 0; }}
 .spark {{ width:100%; height:90px; background:#0d1117; border:1px solid var(--line); border-radius:8px; }}
 .gm {{ color:#d29922; }} .gu {{ color:#8b949e; }}
 .cols {{ display:grid; grid-template-columns:1fr 1fr; gap:18px; }}
 @media(max-width:720px){{ .cols{{grid-template-columns:1fr;}} }}
</style></head><body>
<header>
 <h1>🛰️ Regional AIFS + 미분가능 4D-Var · 진행 대시보드</h1>
 <div class="sub">동아시아 0.25° · 73채널 · 생성 {s.generated} — <code>python3 scripts/build_wiki.py</code> 재실행해 갱신
  · <a href="board.html" style="color:#2f81f7">✏️ 편집 가능한 보드 →</a> (직접 체크·메모)</div>
</header>
<main>

 <section>
  <h2>📊 마일스톤 진행률 — {done}/{total} ({pct}%)</h2>
  <div class="bar"><i></i></div>
  <table>{mrows}</table>
 </section>

 <div class="cols">
  <section>
   <h2>🔄 실행 중 프로세스</h2>
   <ul>{procs}</ul>
  </section>
  <section>
   <h2>📈 학습 손실 (3개년 20k-step)</h2>
   {loss_sparkline(s.loss_curve)}
  </section>
 </div>

 <section>
  <h2>🗄️ 분석 데이터셋 (zarr)</h2>
  <table><tr><th>이름</th><th>크기</th><th>시간 범위</th><th>수정</th></tr>{drows}</table>
 </section>

 <section>
  <h2>📥 원본 ERA5 다운로드</h2>
  <table><tr><th>디렉토리</th><th>크기</th><th>파트</th><th>수정</th></tr>{rrows or "<tr><td class='muted'>없음</td></tr>"}</table>
 </section>

 <section>
  <h2>🧠 체크포인트 · 분석장 · 통계</h2>
  <table><tr><th>파일</th><th>크기</th><th>수정</th></tr>{crows}</table>
 </section>

 <section>
  <h2>🖼️ 예측 산출물 ({len(s.forecasts)})</h2>
  <div class="grid">{gallery}</div>
 </section>

 <div class="cols">
  <section>
   <h2>📝 로그</h2>
   <table>{lrows}</table>
  </section>
  <section>
   <h2>🌿 Git 미커밋 ({git_n})</h2>
   <ul>{git_list or "<li class='muted'>clean</li>"}</ul>
  </section>
 </div>

</main></body></html>"""


def render_board_html(s: Scan) -> str:
    """Interactive, user-editable monitoring board.

    Live auto-scan data is embedded as JS each build, but every user edit
    (milestone overrides, custom checklist, free notes) lives in the browser's
    localStorage so regenerating this file never destroys edits. Export/Import
    buttons round-trip edits through wiki/notes.json for git / cross-machine use.
    """
    data_js = json.dumps(asdict(s), ensure_ascii=False).replace("</", "<\\/")
    return """<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>편집 보드 · Regional AIFS + 4D-Var</title>
<style>
 :root { --bg:#0d1117; --card:#161b22; --line:#30363d; --fg:#e6edf3; --muted:#8b949e; --accent:#2f81f7; }
 * { box-sizing:border-box; }
 body { margin:0; font-family:-apple-system,'Helvetica Neue',sans-serif; background:var(--bg); color:var(--fg); }
 header { padding:20px 32px; border-bottom:1px solid var(--line); display:flex; flex-wrap:wrap; gap:12px; align-items:center; justify-content:space-between; }
 h1 { margin:0; font-size:18px; }
 .sub { color:var(--muted); font-size:12px; }
 main { max-width:1000px; margin:0 auto; padding:24px 32px 80px; }
 section { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px 20px; margin:18px 0; }
 h2 { font-size:14px; margin:0 0 12px; }
 button { background:#21262d; color:var(--fg); border:1px solid var(--line); border-radius:7px; padding:6px 12px; font-size:12px; cursor:pointer; }
 button:hover { border-color:var(--accent); }
 button.primary { background:var(--accent); border-color:var(--accent); color:#fff; }
 input[type=text], textarea { background:#0d1117; color:var(--fg); border:1px solid var(--line); border-radius:6px; padding:7px 9px; font-size:13px; font-family:inherit; }
 textarea { width:100%; min-height:120px; resize:vertical; line-height:1.5; }
 .ms { display:flex; gap:10px; align-items:flex-start; padding:9px 0; border-bottom:1px solid var(--line); }
 .ms:last-child { border-bottom:none; }
 .ms .body { flex:1; }
 .ms .label { font-size:13px; }
 .ms .auto { font-size:11px; color:var(--muted); margin-top:2px; }
 .ms input[type=text] { width:100%; margin-top:5px; }
 .pill { font-size:10px; padding:1px 7px; border-radius:20px; color:#fff; white-space:nowrap; }
 .todo { display:flex; gap:9px; align-items:center; padding:6px 0; }
 .todo input[type=text] { flex:1; border:none; background:transparent; }
 .todo.done input[type=text] { text-decoration:line-through; color:var(--muted); }
 .del { color:#8b949e; background:none; border:none; cursor:pointer; font-size:14px; }
 .del:hover { color:#f85149; }
 .muted { color:var(--muted); } code { background:#1f2630; padding:1px 6px; border-radius:5px; font-size:12px; }
 .row { display:flex; gap:8px; flex-wrap:wrap; }
 #saved { font-size:11px; color:#2ea043; opacity:0; transition:opacity .3s; }
 #saved.show { opacity:1; }
 a { color:var(--accent); }
 .bar { height:9px; background:#21262d; border-radius:6px; overflow:hidden; margin:8px 0; }
 .bar>i { display:block; height:100%; background:linear-gradient(90deg,#1a7f37,#2ea043); transition:width .3s; }
 input[type=checkbox] { width:17px; height:17px; accent-color:var(--accent); cursor:pointer; }
</style></head><body>
<header>
 <div><h1>✏️ 편집 보드 — Regional AIFS + 4D-Var</h1>
 <div class="sub">자동 스캔: <span id="gen"></span> · 편집 내용은 이 브라우저에 자동 저장됩니다 · <a href="index.html">읽기전용 대시보드 →</a></div></div>
 <div class="row">
  <span id="saved">저장됨 ✓</span>
  <button onclick="exportNotes()">📤 notes.json 내보내기</button>
  <button onclick="document.getElementById('imp').click()">📥 가져오기</button>
  <input id="imp" type="file" accept="application/json" style="display:none" onchange="importNotes(event)">
  <button onclick="resetNotes()">초기화</button>
 </div>
</header>
<main>
 <section>
  <h2>📊 마일스톤 — 자동 감지 + 사용자 확인</h2>
  <div class="sub">자동 상태는 파일 스캔 결과입니다. 체크박스로 직접 '확인함' 표시하고, 옆에 메모를 남기세요.</div>
  <div class="bar"><i id="msbar"></i></div>
  <div id="milestones"></div>
 </section>

 <section>
  <h2>✅ 내 체크리스트 (자유 추가)</h2>
  <div id="todos"></div>
  <div class="row" style="margin-top:10px">
   <input id="newtodo" type="text" placeholder="할 일 입력 후 Enter…" style="flex:1" onkeydown="if(event.key==='Enter')addTodo()">
   <button class="primary" onclick="addTodo()">추가</button>
  </div>
 </section>

 <section>
  <h2>📝 자유 메모</h2>
  <textarea id="notes" placeholder="관찰 사항, 다음 단계, 실험 아이디어 등을 자유롭게 적으세요…"></textarea>
 </section>

 <section>
  <h2>🔎 현재 자동 스캔 요약 (읽기전용)</h2>
  <div id="auto"></div>
 </section>
</main>

<script>
const STATUS = __DATA__;
const KEY = 'rdps-wiki-notes-v1';
const pillColor = {done:'#1a7f37',partial:'#bf8700',running:'#0969da',pending:'#6e7781',todo:'#6e7781'};
const pillText = {done:'자동:완료',partial:'자동:부분',running:'자동:진행중',pending:'자동:대기',todo:'자동:예정'};

let state = load();
function load(){ try{ return JSON.parse(localStorage.getItem(KEY)) || {}; }catch(e){ return {}; } }
function persist(){ localStorage.setItem(KEY, JSON.stringify(state)); flash(); }
function flash(){ const s=document.getElementById('saved'); s.classList.add('show'); clearTimeout(flash._t); flash._t=setTimeout(()=>s.classList.remove('show'),1200); }

state.checks = state.checks || {};      // {label: bool}
state.msnotes = state.msnotes || {};    // {label: str}
state.todos = state.todos || [];        // [{text, done}]
state.notes = state.notes || '';

document.getElementById('gen').textContent = STATUS.generated;

function renderMilestones(){
  const box = document.getElementById('milestones'); box.innerHTML='';
  STATUS.milestones.forEach(m=>{
    const checked = !!state.checks[m.label];
    const div = document.createElement('div'); div.className='ms';
    div.innerHTML = `<input type="checkbox" ${checked?'checked':''}>
      <div class="body">
        <span class="label">${esc(m.label)}</span>
        <span class="pill" style="background:${pillColor[m.status]||'#6e7781'}">${pillText[m.status]||m.status}</span>
        <div class="auto">${esc(m.note)}</div>
        <input type="text" placeholder="내 메모…" value="${esc(state.msnotes[m.label]||'')}">
      </div>`;
    div.querySelector('input[type=checkbox]').onchange = e=>{ state.checks[m.label]=e.target.checked; persist(); updateBar(); };
    div.querySelector('input[type=text]').oninput = e=>{ state.msnotes[m.label]=e.target.value; persist(); };
    box.appendChild(div);
  });
  updateBar();
}
function updateBar(){
  const n = STATUS.milestones.length;
  const c = STATUS.milestones.filter(m=>state.checks[m.label]).length;
  document.getElementById('msbar').style.width = n? (c/n*100)+'%':'0';
}

function renderTodos(){
  const box=document.getElementById('todos'); box.innerHTML='';
  if(!state.todos.length){ box.innerHTML='<div class="muted">아직 없음 — 아래에서 추가하세요.</div>'; }
  state.todos.forEach((t,i)=>{
    const div=document.createElement('div'); div.className='todo'+(t.done?' done':'');
    div.innerHTML=`<input type="checkbox" ${t.done?'checked':''}>
      <input type="text" value="${esc(t.text)}">
      <button class="del" title="삭제">✕</button>`;
    div.querySelector('input[type=checkbox]').onchange=e=>{ state.todos[i].done=e.target.checked; persist(); renderTodos(); };
    div.querySelector('input[type=text]').oninput=e=>{ state.todos[i].text=e.target.value; persist(); };
    div.querySelector('.del').onclick=()=>{ state.todos.splice(i,1); persist(); renderTodos(); };
    box.appendChild(div);
  });
}
function addTodo(){ const inp=document.getElementById('newtodo'); const v=inp.value.trim(); if(!v)return; state.todos.push({text:v,done:false}); inp.value=''; persist(); renderTodos(); }

const notesEl=document.getElementById('notes');
notesEl.value=state.notes;
notesEl.oninput=e=>{ state.notes=e.target.value; persist(); };

function renderAuto(){
  const ds=STATUS.datasets.map(d=>{
    const t=d.time? `${d.time.start}→${d.time.end} (${d.time.steps}h)`:'-';
    return `<tr><td><code>${esc(d.name)}</code></td><td>${d.size}</td><td class="muted">${t}</td></tr>`;}).join('');
  const proc = STATUS.processes.length? STATUS.processes.map(p=>`<li class="muted">${esc(p)}</li>`).join('')
    : '<li class="muted">실행 중 프로세스 없음</li>';
  document.getElementById('auto').innerHTML =
    `<table style="width:100%;border-collapse:collapse;font-size:13px">${ds}</table>
     <ul style="margin:10px 0 0">${proc}</ul>`;
}

function exportNotes(){
  const blob=new Blob([JSON.stringify(state,null,2)],{type:'application/json'});
  const a=document.createElement('a'); a.href=URL.createObjectURL(blob);
  a.download='notes.json'; a.click();
}
function importNotes(ev){
  const f=ev.target.files[0]; if(!f)return; const r=new FileReader();
  r.onload=()=>{ try{ state=Object.assign(state,JSON.parse(r.result)); persist(); renderAll(); alert('가져왔습니다.'); }catch(e){ alert('JSON 파싱 실패: '+e); } };
  r.readAsText(f);
}
function resetNotes(){ if(confirm('이 브라우저의 모든 편집을 지울까요? (notes.json은 영향 없음)')){ localStorage.removeItem(KEY); location.reload(); } }

function esc(s){ return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;'); }
function renderAll(){ renderMilestones(); renderTodos(); notesEl.value=state.notes; renderAuto(); }
renderAll();
</script>
</body></html>""".replace("__DATA__", data_js)


def main() -> None:
    WIKI.mkdir(exist_ok=True)
    s = scan()
    (WIKI / "status.json").write_text(json.dumps(asdict(s), ensure_ascii=False, indent=2))
    (WIKI / "index.html").write_text(render_html(s))
    (WIKI / "board.html").write_text(render_board_html(s))
    done = sum(1 for m in s.milestones if m["status"] == "done")
    print(f"[wiki] wrote {WIKI/'index.html'} (read-only)")
    print(f"[wiki] wrote {WIKI/'board.html'} (editable; edits persist in browser)")
    print(f"[wiki] milestones {done}/{len(s.milestones)} auto-done")
    print(f"[wiki] open: file://{(WIKI/'index.html').resolve()}")


if __name__ == "__main__":
    sys.exit(main())
