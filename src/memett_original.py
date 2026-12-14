"""
Unadapted MemeTT baseline on a 300-meme sample (task 9), compared with our pipeline.

The proposal's baseline (1) is MemeTT without our adaptations. A full run would take about
6 GPU-hours, so it runs on a fixed random sample of 300 Ukrainian memes
(data/splits/memett_original_sample300_ids.csv, seed 42, memes the v3 extraction handled).

Rows of the comparison, all on the same 300 memes and clustered with the same MemeTT code
and settings:

  original      prompt "memett" (a reconstruction of the original MemeTT extraction:
                English, image only, no OCR text, no faces), no canonicalization, generic
                targets kept: everything unadapted;
  v3_unadapted  our extraction (Qwen3-VL-30B, prompt v3: Ukrainian, OCR text, recognized faces),
                but no canonicalization and generic targets kept: shows what the prompt alone gives;
  adapted       our full pipeline (= memett_ukr_v3, restricted to the sample).

The same model (qwen3-vl:30b-a3b-instruct) runs both prompts, so the comparison is about the
adaptations, not the model. Canonical targets of the two v3 rows come from the run on all
2,390 memes. Checks (split figure topics, mixed-side clusters, generic-topic clusters) are
the ones of the ablation (src/ablation.py), with English names and words for the baseline.

Input: the Kaggle output of notebook 04 in MODE = "sample", put into
experiments/vlm_extraction/qwen3-vl_30b-a3b-instruct_memett/.

Outputs: outputs/memett_original_sample300/<row>/ (MemeTT outputs),
outputs/memett_original_sample300/comparison.csv and summary.md.

Usage (from the project root, CPU, a few minutes):
    python src/memett_original.py
"""

from pathlib import Path
import argparse

import pandas as pd

import ablation
from ablation import checks, figure_names, run

PROJECT_ROOT = Path.cwd()
SRC = Path(__file__).resolve().parent
SAMPLE_IDS = PROJECT_ROOT / "data" / "splits" / "memett_original_sample300_ids.csv"
RUN_DIR = PROJECT_ROOT / "experiments" / "vlm_extraction" / "qwen3-vl_30b-a3b-instruct_memett"
RESULTS = RUN_DIR / "qwen3-vl_30b-a3b-instruct_memett_memett_original_sample300_ids.jsonl"
ADAPTED = PROJECT_ROOT / "data" / "processed" / "07_viewpoints_faces_v3.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "memett_original_sample300"

DESCRIPTIONS = {
    "original": "MemeTT-style prompt (English, image only), raw targets, generic kept",
    "v3_unadapted": "our prompt v3 (Ukrainian, OCR, faces), raw targets, generic kept",
    "adapted": "our full pipeline (prompt v3 + canonicalization + faces + generic filter)",
}
COLUMNS = [
    "row", "description", "memes_with_viewpoint", "viewpoints_per_meme",
    "coverage_narrative_cluster", "coverage_any_cluster", "n_narrative_clusters",
    "n_residual_clusters", "n_topics", "named_figure_clusters", "figure_topic_splits",
    "mixed_side_clusters", "generic_topic_clusters", "silhouette_original_cosine",
]


def original_viewpoints():
    """Viewpoint table of the baseline run, without canonicalization (mode raw)."""
    if not RESULTS.exists():
        raise SystemExit(f"{RESULTS} not found: download the Kaggle output of notebook 04 "
                         f"(MODE = \"sample\") into {RUN_DIR}")
    table = RUN_DIR / f"{RESULTS.stem}_viewpoints.csv"
    if not table.exists():
        run([SRC / "semantic_report.py", "--jsonl", RESULTS, "--out-dir", RUN_DIR])
    output = OUTPUT_DIR / "_canonical" / "05_viewpoints_raw.csv"
    if not output.exists():
        run([SRC / "semantic_canonicalize.py", "--viewpoints", table, "--report-dir", output.parent,
             "--output", output, "--mode", "raw"])
    return output


def cluster(name, viewpoints, keep_generic):
    folder = OUTPUT_DIR / name
    if (folder / "metrics.csv").exists():
        return folder
    command = [SRC / "memett_clustering.py", "--dataset", "ukr", "--ids", SAMPLE_IDS,
               "--viewpoints", viewpoints, "--output-dir", folder]
    run(command + (["--keep-generic"] if keep_generic else []))
    return folder


def extraction_stats(viewpoints):
    table = pd.read_csv(viewpoints)
    table = table[table["meme_id"].isin(pd.read_csv(SAMPLE_IDS)["meme_id"])]
    n_memes = len(pd.read_csv(SAMPLE_IDS))
    return {"memes_with_viewpoint": table["meme_id"].nunique(),
            "viewpoints_per_meme": round(len(table) / n_memes, 2)}


def main():
    argparse.ArgumentParser(description=__doc__.split("\n\n")[0]).parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ablation.OUTPUT_DIR = PROJECT_ROOT / "outputs" / "ablation"   # reuse its raw v3 table
    inputs = {
        "original": (original_viewpoints(), True),
        "v3_unadapted": (ablation.canonical_table("raw"), True),
        "adapted": (ADAPTED, False),
    }
    figures = figure_names()
    rows = []
    for name, (viewpoints, keep_generic) in inputs.items():
        folder = cluster(name, viewpoints, keep_generic)
        metrics = pd.read_csv(folder / "metrics.csv").iloc[0].to_dict()
        rows.append({**metrics, **checks(folder, figures), **extraction_stats(viewpoints),
                     "row": name, "description": DESCRIPTIONS[name]})
    table = pd.DataFrame(rows)[COLUMNS]
    table.to_csv(OUTPUT_DIR / "comparison.csv", index=False)

    shown = table.copy()
    for column in ("coverage_narrative_cluster", "coverage_any_cluster"):
        shown[column] = shown[column].map(lambda v: f"{v:.0%}")
    shown["silhouette_original_cosine"] = shown["silhouette_original_cosine"].map(lambda v: f"{v:.3f}")
    lines = ["| " + " | ".join(shown.columns) + " |", "|" + "---|" * len(shown.columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in shown.itertuples(index=False)]
    text = "# Unadapted MemeTT vs our pipeline, 300-meme sample (task 9)\n\n" + "\n".join(lines) + "\n"
    (OUTPUT_DIR / "summary.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved: {OUTPUT_DIR / 'comparison.csv'}, {OUTPUT_DIR / 'summary.md'}")


if __name__ == "__main__":
    main()
