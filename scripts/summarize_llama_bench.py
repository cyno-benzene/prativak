"""Pretty-print llama-bench JSON output as markdown + summary."""
import json
import sys
from pathlib import Path

for path_str in sys.argv[1:]:
    p = Path(path_str)
    if not p.exists():
        print(f"Missing: {p}")
        continue
    raw = p.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16", errors="replace").strip()
    else:
        text = raw.decode("utf-8-sig", errors="replace").strip()
    start = text.find("[")
    end = text.rfind("]")
    if start < 0 or end < start:
        print(f"No JSON array in {p}")
        continue
    rows = json.loads(text[start : end + 1])
    print(f"\n=== {p.name} ({len(rows)} rows) ===")
    print("| Model | Backend/ngl | Thr | Depth | Prompt | Gen | tok/s | ms/tok | Size MB |")
    print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        name = Path(r.get("model_filename", "")).name
        ngl = r.get("n_gpu_layers", "?")
        t = r.get("n_threads", "?")
        d = r.get("n_depth", 0)
        pp = r.get("n_prompt", 0)
        ng = r.get("n_gen", 0)
        ts = float(r.get("avg_ts", 0.0))
        ms = 1000.0 / ts if ts > 0 else 0.0
        sz = r.get("model_size", 0) / (1024 * 1024)
        print(f"| `{name}` | ngl={ngl} | {t} | {d} | {pp} | {ng} | {ts:.2f} | {ms:.1f} | {sz:.1f} |")
