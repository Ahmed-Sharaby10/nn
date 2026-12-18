"""
Lightweight Team Labeling Helper for Handwritten OCR (Zero External Dependencies).

Features:
  1. --split-shards N : Splits processed_data/lines_to_label.csv into N writer-grouped CSVs
                        in processed_data/shards/ so 9-11 teammates can label in parallel.
  2. --serve          : Launches a local browser UI (http://127.0.0.1:8765) showing each
                        cropped line image, M01-M20 one-click equation fill, P01-P20
                        reference text viewer, keyboard shortcuts (Enter = Save & Next,
                        Ctrl+Delete = Mark Skip/Noise), and auto-save.
  3. --merge          : Merges all labeled shard CSVs back into processed_data/lines_labeled.csv.
"""

import argparse
import csv
import json
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Dict, List

from src.data_prep.ground_truth import MATH_SAMPLES, PARAGRAPHS

FIELDNAMES = [
    "line_id", "category", "split", "writer", "page_path",
    "line_path", "line_idx", "width", "height", "sample_id", "text",
]


def split_into_shards(input_csv: Path, shards_dir: Path, num_shards: int) -> None:
    """Split lines_to_label.csv into N writer-grouped CSV shards for teammates."""
    with input_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Group by page_path so one teammate always gets all lines of a page together
    pages: Dict[str, List[dict]] = {}
    for r in rows:
        pages.setdefault(r["page_path"], []).append(r)

    page_keys = sorted(pages.keys())
    buckets: List[List[dict]] = [[] for _ in range(num_shards)]
    for i, pk in enumerate(page_keys):
        buckets[i % num_shards].extend(pages[pk])

    shards_dir.mkdir(parents=True, exist_ok=True)
    for idx, bucket in enumerate(buckets, 1):
        out_path = shards_dir / f"shard_{idx:02d}.csv"
        with out_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDNAMES)
            w.writeheader()
            w.writerows(bucket)
        print(f"Wrote {out_path} ({len(bucket)} lines)")


def merge_shards(shards_dir: Path, output_csv: Path) -> None:
    """Merge labeled shard CSVs, dropping SKIP/empty lines, into lines_labeled.csv."""
    merged = []
    skipped = 0
    unlabeled = 0
    for shard in sorted(shards_dir.glob("shard_*.csv")):
        with shard.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                txt = r.get("text", "").strip()
                if txt == "__SKIP__":
                    skipped += 1
                elif not txt:
                    unlabeled += 1
                else:
                    merged.append(r)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()
        w.writerows(merged)

    print(
        f"Merged -> {output_csv} | Labeled: {len(merged)} | "
        f"Skipped/Noise: {skipped} | Still unlabeled: {unlabeled}"
    )


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>Handwriting OCR Line Labeler</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; }
  header { background: #1e293b; padding: 12px 20px; display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #334155; }
  main { max-width: 1100px; margin: 20px auto; padding: 0 16px; }
  .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; margin-bottom: 16px; }
  .line-img-box { background: #ffffff; padding: 12px; border-radius: 8px; text-align: center; overflow-x: auto; }
  .line-img-box img { max-height: 150px; max-width: 100%; border: 1px solid #cbd5e1; }
  .meta { font-size: 13px; color: #94a3b8; display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 10px; }
  .badge { background: #334155; color: #f8fafc; padding: 2px 8px; border-radius: 999px; font-weight: 600; }
  .controls { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-top: 12px; }
  input[type=text], select { background: #0f172a; color: #f8fafc; border: 1px solid #475569; border-radius: 6px; padding: 10px 12px; font-size: 16px; }
  input#textInput { flex: 1; min-width: 320px; font-family: Consolas, monospace; }
  button { border: none; border-radius: 6px; padding: 10px 14px; font-size: 14px; font-weight: 600; cursor: pointer; }
  .btn-primary { background: #2563eb; color: #fff; }
  .btn-skip { background: #dc2626; color: #fff; }
  .btn-sec { background: #475569; color: #fff; }
  .btn-chip { background: #0f766e; color: #fff; font-size: 13px; padding: 6px 10px; margin: 4px 4px 0 0; font-family: Consolas, monospace; }
  .ref-box { background: #0f172a; border: 1px solid #334155; border-radius: 6px; padding: 10px 12px; font-size: 14px; line-height: 1.5; margin-top: 10px; color: #cbd5e1; }
  .progress { font-size: 14px; color: #38bdf8; font-weight: 600; }
</style>
</head>
<body>
<header>
  <div><strong>Handwriting OCR Line Labeler</strong></div>
  <div class="progress" id="progressText">Loading...</div>
</header>
<main>
  <div class="card">
    <div class="meta" id="metaBar"></div>
    <div class="line-img-box"><img id="lineImg" src="" alt="Line crop" /></div>
    <div class="controls">
      <select id="sampleSelect" onchange="renderRef()"></select>
      <input id="textInput" type="text" placeholder="Type or click quick-fill exact text for this line..." />
      <button class="btn-primary" onclick="saveAndNext()">Save &amp; Next (Enter)</button>
      <button class="btn-skip" onclick="markSkip()">Skip / Noise</button>
    </div>
    <div class="controls">
      <button class="btn-sec" onclick="go(-1)">&larr; Prev</button>
      <button class="btn-sec" onclick="go(1)">Next &rarr;</button>
      <button class="btn-sec" onclick="jumpNextUnlabeled()">Jump to Next Unlabeled</button>
      <label style="font-size:13px;color:#94a3b8;margin-left:auto;">
        <input type="checkbox" id="showPageToggle" onchange="togglePage()" /> Show full page context
      </label>
    </div>
    <div id="refArea" class="ref-box" style="display:none;"></div>
  </div>
  <div class="card" id="pageBox" style="display:none;text-align:center;">
    <img id="pageImg" src="" style="max-width:100%;max-height:700px;border-radius:6px;" />
  </div>
</main>
<script>
let DATA = [];
let GT_MATH = {};
let GT_PARA = {};
let IDX = 0;

async function init() {
  const res = await fetch('/api/init');
  const payload = await res.json();
  DATA = payload.rows;
  GT_MATH = payload.math;
  GT_PARA = payload.paragraphs;
  jumpNextUnlabeled(true);
}

function updateProgress() {
  const labeled = DATA.filter(r => r.text && r.text !== '__SKIP__').length;
  const skipped = DATA.filter(r => r.text === '__SKIP__').length;
  document.getElementById('progressText').textContent =
    `Line ${IDX + 1} / ${DATA.length}  |  Labeled: ${labeled}  |  Skipped: ${skipped}`;
}

function populateSelect(cat, currentId) {
  const sel = document.getElementById('sampleSelect');
  sel.innerHTML = '<option value="">-- Sample ID --</option>';
  const keys = (cat === 'math') ? Object.keys(GT_MATH) : Object.keys(GT_PARA);
  for (const k of keys) {
    const opt = document.createElement('option');
    opt.value = k;
    opt.textContent = k;
    if (k === currentId) opt.selected = true;
    sel.appendChild(opt);
  }
}

function renderRef() {
  const r = DATA[IDX];
  const sid = document.getElementById('sampleSelect').value;
  const area = document.getElementById('refArea');
  if (!sid) { area.style.display = 'none'; return; }
  area.style.display = 'block';
  if (r.category === 'math' && GT_MATH[sid]) {
    let html = `<div><strong>${sid} — ${GT_MATH[sid].title}</strong> (click an equation to fill):</div><div>`;
    for (const eq of GT_MATH[sid].lines) {
      const safe = eq.replace(/"/g, '&quot;');
      html += `<button class="btn-chip" onclick="fillText('${safe}')">${eq}</button>`;
    }
    html += '</div>';
    area.innerHTML = html;
  } else if (GT_PARA[sid]) {
    area.innerHTML = `<div><strong>${sid} Reference Paragraph:</strong></div><div style="margin-top:6px;">${GT_PARA[sid]}</div>`;
  }
}

function fillText(txt) {
  const inp = document.getElementById('textInput');
  inp.value = txt;
  inp.focus();
}

function render() {
  if (!DATA.length) return;
  const r = DATA[IDX];
  updateProgress();
  document.getElementById('metaBar').innerHTML =
    `<span class="badge">${r.category.toUpperCase()}</span>` +
    `<span class="badge">${r.split}</span>` +
    `<span>Writer: <b>${r.writer}</b></span>` +
    `<span>Line ID: ${r.line_id}</span>` +
    `<span>Size: ${r.width}×${r.height}</span>`;
  document.getElementById('lineImg').src = '/img?path=' + encodeURIComponent(r.line_path);
  document.getElementById('pageImg').src = '/img?path=' + encodeURIComponent(r.page_path);
  populateSelect(r.category, r.sample_id || '');
  document.getElementById('textInput').value = (r.text === '__SKIP__') ? '' : (r.text || '');
  renderRef();
  document.getElementById('textInput').focus();
}

async function saveCurrent(textVal) {
  const r = DATA[IDX];
  const sid = document.getElementById('sampleSelect').value;
  r.sample_id = sid;
  r.text = textVal;
  await fetch('/api/save', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ index: IDX, sample_id: sid, text: textVal })
  });
}

async function saveAndNext() {
  const val = document.getElementById('textInput').value.trim();
  await saveCurrent(val);
  go(1);
}

async function markSkip() {
  await saveCurrent('__SKIP__');
  go(1);
}

function go(delta) {
  IDX = Math.max(0, Math.min(DATA.length - 1, IDX + delta));
  render();
}

function jumpNextUnlabeled(fromZero = false) {
  const start = fromZero ? 0 : IDX + 1;
  for (let i = start; i < DATA.length; i++) {
    if (!DATA[i].text) { IDX = i; render(); return; }
  }
  IDX = Math.min(start, DATA.length - 1);
  render();
}

function togglePage() {
  document.getElementById('pageBox').style.display =
    document.getElementById('showPageToggle').checked ? 'block' : 'none';
}

document.getElementById('textInput').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') { e.preventDefault(); saveAndNext(); }
});

init();
</script>
</body>
</html>
"""


def serve_labeler(csv_path: Path, port: int = 8765) -> None:
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    def persist() -> None:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDNAMES)
            w.writeheader()
            w.writerows(rows)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return  # quiet console

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/init":
                payload = json.dumps(
                    {"rows": rows, "math": MATH_SAMPLES, "paragraphs": PARAGRAPHS}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if parsed.path == "/img":
                qs = urllib.parse.parse_qs(parsed.query)
                img_path = Path(qs.get("path", [""])[0])
                if img_path.exists() and img_path.is_file():
                    data = img_path.read_bytes()
                    ctype = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
                    self.send_response(200)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            if self.path == "/api/save":
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                idx = int(body["index"])
                if 0 <= idx < len(rows):
                    rows[idx]["sample_id"] = body.get("sample_id", "")
                    rows[idx]["text"] = body.get("text", "")
                    persist()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"ok": true}')
                return
            self.send_response(404)
            self.end_headers()

    server = HTTPServer(("127.0.0.1", port), Handler)
    print(f"Labeling UI running at http://127.0.0.1:{port} (editing {csv_path})")
    print("Press Ctrl+C to stop.")
    server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description="Team line-labeling helper.")
    parser.add_argument("--csv", type=Path, default=Path("processed_data/lines_to_label.csv"))
    parser.add_argument("--shards-dir", type=Path, default=Path("processed_data/shards"))
    parser.add_argument("--split-shards", type=int, default=0, help="Split CSV into N teammate shards")
    parser.add_argument("--merge", action="store_true", help="Merge labeled shards into lines_labeled.csv")
    parser.add_argument("--serve", action="store_true", help="Launch local browser labeling UI")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    if args.split_shards > 0:
        split_into_shards(args.csv, args.shards_dir, args.split_shards)
    elif args.merge:
        merge_shards(args.shards_dir, Path("processed_data/lines_labeled.csv"))
    elif args.serve:
        serve_labeler(args.csv, port=args.port)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
