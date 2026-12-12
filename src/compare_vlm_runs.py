"""
Compare VLM extraction runs on the same memes (the go / no-go benchmark for a stronger model).

Typical use: the 60-meme benchmark (data/splits/benchmark_ukr60_ids.csv; 30 memes with a
confidently recognized face, 30 without) extracted by
  - the current setup, Qwen2.5-VL-7B + prompt v2 (already in data/processed/04_semantic.jsonl),
  - Qwen2.5-VL-7B + prompt v3 (shows the effect of the prompt alone),
  - the stronger model + prompt v3.

Automatic indicators per run (all on the benchmark memes):
  - valid: share of memes with valid JSON;
  - s_per_meme: median seconds per meme and the estimated GPU-hours for all 2,390 Ukrainian
    memes (the v2 baseline was timed on a different GPU, so compare speed only between new runs);
  - generic_targets: share of targets that describe appearance ("чоловік в костюмі", a man in a suit);
  - named_figure_recall: memes with a recognized face (score >= 0.45) where one of the
    recognized people is a target;
  - vague_opinions: opinions that only repeat the sentiment or an emotion ("негативна",
    "негативне ставлення до цього", "смішно": negative, a negative attitude to this, funny).
These are proxies: the decision is made by reading the side-by-side page and filling in
the marking sheet (target correct? opinion specific? which run is best for this meme?).

Outputs (in --out-dir, default experiments/vlm_benchmark/):
  - benchmark_summary.csv: the indicators above;
  - benchmark_compare.html: image, OCR and recognized figures next to every run's output;
  - benchmark_marks.csv: one row per meme for marking by hand.

Usage (from the project root):
    python src/compare_vlm_runs.py \\
        --run "7b v2=data/processed/04_semantic.jsonl" \\
        --run "7b v3=experiments/vlm_benchmark/qwen2.5vl_7b_v3_benchmark_ukr60_ids.jsonl" \\
        --run "30b v3=experiments/vlm_benchmark/qwen3-vl_30b-a3b-instruct_v3_benchmark_ukr60_ids.jsonl"
"""

from pathlib import Path
import argparse
import base64
import html
import io
import json
import re

import pandas as pd
from PIL import Image

from semantic_canonicalize import is_generic, normalize


PROJECT_ROOT = Path.cwd()
METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "03_metadata_ocr.csv"
FACES_PATH = PROJECT_ROOT / "data" / "processed" / "06_faces.csv"
IDS_PATH = PROJECT_ROOT / "data" / "splits" / "benchmark_ukr60_ids.csv"
OUT_DIR = PROJECT_ROOT / "experiments" / "vlm_benchmark"
N_UKR_MEMES = 2390
FACE_MIN_SCORE = 0.45
# An opinion is "vague" when every word of it only repeats the sentiment or an emotion:
# "негативна" (negative; the most common v2 opinion, 175 times), "негативне ставлення до
# цього" (a negative attitude to this), "негативно відчувається" (feels negative), "смішно"
# (funny). Such opinions say nothing about the claim.
# Stems of: negative, positive, neutral, attitude, feel, relate, show, mood, funny, irony,
# humour, joke, sarcasm, comic, mockery, laughter, plus filler words (this, to, situation,
# him, her, them, his, actions, self, very, causes, reflects, emotion, reaction, and).
VAGUE_STEMS = ("негатив", "позитив", "нейтрал", "ставлен", "відчува", "відноси", "показу", "настр",
               "смішн", "іроні", "гумор", "жарт", "сарказ", "кумедн", "насміш", "сміх", "це", "до",
               "цього", "ситуац", "нього", "неї", "них", "його", "її", "дій", "себе", "дуже", "викликає",
               "відображ", "емоці", "реакці", "і", "та")


def load_run(path):
    records = {}
    with open(path, encoding="utf-8") as file:
        for line in file:
            if line.strip():
                record = json.loads(line)
                records[record["meme_id"]] = record
    return records


def is_vague(opinion):
    words = re.findall(r"\w+", normalize(opinion))
    return bool(words) and all(word.startswith(VAGUE_STEMS) for word in words)


def recognized(min_score):
    faces = pd.read_csv(FACES_PATH)
    faces = faces[faces["name"].notna() & (faces["name"] != "") & (faces["best_score"] >= min_score)]
    return faces.groupby("meme_id")["name"].agg(lambda s: list(dict.fromkeys(s))).to_dict()


def indicators(label, records, ids, figures):
    rows = [records.get(m) for m in ids]
    ok = [r for r in rows if r and r["ok"]]
    viewpoints = [v for r in ok for v in r["parsed"]["viewpoints"]]
    targets = [normalize(v["target"]) for v in viewpoints]
    seconds = pd.Series([r["seconds"] for r in rows if r and r.get("seconds")])
    with_faces = [r for r in ok if r["meme_id"] in figures]
    found = sum(any(normalize(v["target"]) in figures[r["meme_id"]] for v in r["parsed"]["viewpoints"])
                for r in with_faces)
    return {
        "run": label,
        "memes": len(ids),
        "valid": round(len(ok) / len(ids), 3),
        "s_per_meme": round(seconds.median(), 1) if len(seconds) else None,
        "gpu_hours_for_ukr": round(seconds.median() * N_UKR_MEMES / 3600, 1) if len(seconds) else None,
        "viewpoints_per_meme": round(len(viewpoints) / max(len(ok), 1), 2),
        "generic_targets": round(sum(map(is_generic, targets)) / max(len(targets), 1), 3),
        "named_figure_recall": round(found / max(len(with_faces), 1), 3),
        "vague_opinions": round(sum(map(is_vague, (v["opinion"] for v in viewpoints))) / max(len(viewpoints), 1), 3),
    }


def thumbnail(path, size=360):
    with Image.open(path) as image:
        image = image.convert("RGB")
        image.thumbnail((size, size))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=80)
    return base64.b64encode(buffer.getvalue()).decode()


def run_cell(record):
    if record is None:
        return "<td class='missing'>not run</td>"
    if not record["ok"]:
        return f"<td class='missing'>failed: {html.escape(str(record.get('error')))}</td>"
    parsed = record["parsed"]
    items = "".join(
        f"<li><b>{html.escape(v['target'])}</b> · {html.escape(v['aspect'])} → {html.escape(v['opinion'])} "
        f"<span class='{v['sentiment']}'>{v['sentiment']}</span></li>" for v in parsed["viewpoints"])
    return (f"<td><p class='msg'>{html.escape(parsed['key_message'])}</p><ul>{items}</ul>"
            f"<p class='desc'>{html.escape(parsed['description'])}</p></td>")


def write_html(runs, ids, metadata, figures, summary, path):
    head = "".join(f"<th>{html.escape(label)}</th>" for label in runs)
    table = summary.to_html(index=False)
    parts = ['<!DOCTYPE html><html lang="uk"><head><meta charset="utf-8"><title>VLM benchmark</title><style>'
             "body{font-family:sans-serif;margin:16px;font-size:13px}table{border-collapse:collapse}"
             "td,th{border:1px solid #ccc;padding:6px;vertical-align:top}td{max-width:330px}"
             ".msg{font-weight:600}.desc{color:#666}.missing{color:#a00}"
             ".negative{color:#b00}.positive{color:#070}.neutral{color:#666}.mixed{color:#a60}"
             "img{max-width:300px}</style></head><body><h1>VLM benchmark</h1>",
             f"<h2>Indicators</h2>{table}<h2>Memes</h2><table><tr><th>Meme</th>{head}</tr>"]
    for meme_id in ids:
        meta = metadata.loc[meme_id]
        names = ", ".join(figures.get(meme_id, [])) or "—"
        parts.append(f"<tr><td><b>{meme_id}</b><br><img src='data:image/jpeg;base64,{thumbnail(PROJECT_ROOT / meta['image_path'])}'>"
                     f"<p>Faces: {html.escape(names)}</p><p class='desc'>OCR: {html.escape(str(meta['ocr_raw'])[:300])}</p></td>")
        parts.extend(run_cell(records.get(meme_id)) for records in runs.values())
        parts.append("</tr>")
    parts.append("</table></body></html>")
    path.write_text("".join(parts), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", required=True, help='"label=path/to/results.jsonl", repeat per run')
    parser.add_argument("--ids", default=IDS_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--face-min-score", type=float, default=FACE_MIN_SCORE)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ids = pd.read_csv(args.ids)["meme_id"].tolist()
    metadata = pd.read_csv(METADATA_PATH).set_index("meme_id")
    figures = recognized(args.face_min_score)
    runs = {}
    for spec in args.run:
        label, path = spec.split("=", 1)
        runs[label.strip()] = load_run(path.strip())

    summary = pd.DataFrame([indicators(label, records, ids, figures) for label, records in runs.items()])
    summary.to_csv(args.out_dir / "benchmark_summary.csv", index=False)
    write_html(runs, ids, metadata, figures, summary, args.out_dir / "benchmark_compare.html")
    marks = pd.DataFrame({"meme_id": ids, "recognized_faces": ["; ".join(figures.get(m, [])) for m in ids]})
    for label in runs:
        marks[f"{label}: target_ok (0/1)"] = ""
        marks[f"{label}: opinion_specific (0/1)"] = ""
    marks["best_run"] = ""
    marks["notes"] = ""
    marks.to_csv(args.out_dir / "benchmark_marks.csv", index=False)

    print(summary.to_string(index=False))
    print(f"\nSaved to {args.out_dir}: benchmark_summary.csv, benchmark_compare.html, benchmark_marks.csv")


if __name__ == "__main__":
    main()
