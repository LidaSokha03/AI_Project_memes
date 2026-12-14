"""
Ablation of our MemeTT adaptations (task 8).

All variants use the same Qwen3-VL-30B / prompt v3 extraction of the 2,390 Ukrainian memes
and the same MemeTT settings; each one switches off one adaptation:

  full            canonicalization + face names (with role words) + generic targets skipped
  no_roles        face names, but role words ("президент", a president) are not replaced
  no_faces        no face names at all
  no_side_split   canonicalization may merge forms across war sides
  no_merge        only name variants are merged (Дональд Трамп -> трамп), no embedding merge
  raw_targets     no canonicalization: lower-cased, cleaned target strings
  keep_generic    generic targets ("чоловік", a man) are kept as topics
  none            all of the above off: raw targets, no faces, generic targets kept

The earlier runs with Qwen2.5-VL-7B / prompt v2 (outputs/memett_ukr, outputs/memett_ukr_faces)
are added to the table as the extraction ablation; they are not recomputed.

Besides the clustering metrics of memett_clustering.py, the table has three checks that
point at what each adaptation is for:
  - figure_topic_splits: topics that name a public figure without being his canonical
    name ("володимир путін" next to "путін"); canonicalization should bring it to 0;
  - mixed_side_clusters: narrative clusters whose raw targets mention both Ukraine and
    Russia (Ukrainian and Russian soldiers in one cluster);
  - generic_topic_clusters: narrative clusters about a generic target.

Outputs: outputs/ablation/<variant>/ (intermediate tables + MemeTT outputs),
outputs/ablation/ablation_table.csv and outputs/ablation/summary.md.

Usage (from the project root; CPU, a few minutes per variant):
    python src/ablation.py               # runs what is missing, then builds the table
    python src/ablation.py --table-only  # rebuilds the table from existing outputs

The intermediate tables (outputs/ablation/_canonical/) and viewpoint_assignments.csv are not
in git; a fresh clone runs the variants again (≈ 15 min on a laptop CPU).
"""

from pathlib import Path
import argparse
import subprocess
import sys

import pandas as pd

from semantic_canonicalize import is_generic, normalize, war_side

PROJECT_ROOT = Path.cwd()
SRC = Path(__file__).resolve().parent
VIEWPOINTS = PROJECT_ROOT / "experiments" / "vlm_extraction" / "qwen3-vl_30b-a3b-instruct_v3" / \
    "04_semantic_v3_ukr_viewpoints.csv"
FIGURES_PATH = PROJECT_ROOT / "data" / "reference" / "public_figures.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "ablation"

# variant: (canonicalization mode, face names: "roles" / "no-roles" / None, keep generic targets)
VARIANTS = {
    "full": ("full", "roles", False),
    "no_roles": ("full", "no-roles", False),
    "no_faces": ("full", None, False),
    "no_side_split": ("no-side-split", "roles", False),
    "no_merge": ("no-merge", "roles", False),
    "raw_targets": ("raw", "roles", False),
    "keep_generic": ("full", "roles", True),
    "none": ("raw", None, True),
}
DESCRIPTIONS = {
    "full": "all adaptations (= memett_ukr_v3)",
    "no_roles": "no role words as targets",
    "no_faces": "no face names",
    "no_side_split": "no war-side split in canonicalization",
    "no_merge": "no embedding merge of targets (names only)",
    "raw_targets": "no target canonicalization",
    "keep_generic": "generic targets kept",
    "none": "no adaptations (raw targets, no faces, generic kept)",
}
# Earlier runs, same MemeTT code: the extraction ablation.
EARLIER_RUNS = {
    "7b_v2_faces": (PROJECT_ROOT / "outputs" / "memett_ukr_faces",
                    "Qwen2.5-VL-7B + prompt v2 instead of Qwen3-VL-30B + v3 (with faces)"),
    "7b_v2": (PROJECT_ROOT / "outputs" / "memett_ukr",
              "Qwen2.5-VL-7B + prompt v2, no faces"),
}


def relative(value):
    """Paths relative to the project root, so the saved settings don't contain a home folder."""
    path = Path(value)
    return str(path.relative_to(PROJECT_ROOT)) if path.is_absolute() and path.is_relative_to(PROJECT_ROOT) else str(value)


def run(command):
    command = [relative(c) for c in command]
    print("$", " ".join(command), flush=True)
    subprocess.run([sys.executable, *command], check=True, stdout=subprocess.DEVNULL)


def canonical_table(mode):
    folder = OUTPUT_DIR / "_canonical" / mode
    path = folder / "05_viewpoints_canonical.csv"
    if not path.exists():
        run([SRC / "semantic_canonicalize.py", "--viewpoints", VIEWPOINTS, "--report-dir", folder,
             "--output", path, "--mode", mode])
    return path


def faces_table(mode, faces):
    path = OUTPUT_DIR / "_canonical" / mode / f"07_viewpoints_faces_{faces}.csv"
    if not path.exists():
        command = [SRC / "apply_face_names.py", "--viewpoints", canonical_table(mode), "--output", path]
        run(command + (["--no-roles"] if faces == "no-roles" else []))
    return path


def run_variant(name):
    mode, faces, keep_generic = VARIANTS[name]
    folder = OUTPUT_DIR / name
    if (folder / "metrics.csv").exists():
        return
    viewpoints = faces_table(mode, faces) if faces else canonical_table(mode)
    command = [SRC / "memett_clustering.py", "--dataset", "ukr", "--viewpoints", viewpoints,
               "--output-dir", folder]
    run(command + (["--keep-generic"] if keep_generic else []))


def figure_names():
    """Canonical names of the public figures: the Ukrainian surname, and the English surname
    for runs with English output (the MemeTT baseline, task 9)."""
    figures = pd.read_csv(FIGURES_PATH)
    english = [normalize(n).split()[-1] for n in figures["name_en"]]
    return list(dict.fromkeys([normalize(n) for n in figures["name_uk"]] + english))


# English counterparts of the Ukrainian checks, for runs with English output (task 9).
ENGLISH_GENERIC_HEADS = {"man", "men", "woman", "women", "person", "people", "guy", "girl", "boy",
                         "child", "children", "kid", "character", "characters", "figure", "individual"}


def side(target):
    """Which side of the war a raw target mentions, in Ukrainian or English (see war_side)."""
    form = normalize(target)
    ukraine, russia = war_side(form)
    tokens = form.split()
    return (ukraine or any(t.startswith("ukrain") for t in tokens),
            russia or any(t.startswith("russia") for t in tokens))


def generic_topic(topic):
    tokens = [t for t in topic.split() if t not in {"a", "an", "the"}]
    return is_generic(topic) or (bool(tokens) and tokens[0] in ENGLISH_GENERIC_HEADS)


def checks(folder, figures):
    """The three adaptation checks (see the docstring) for one MemeTT output folder."""
    leaves = pd.read_csv(folder / "leaves.csv")
    narrative = leaves[~leaves["is_residual"]]
    topics = set(narrative["topic"].astype(str))
    splits = sum(1 for t in topics if t not in figures and any(f in t.split() for f in figures))

    viewpoints = pd.read_csv(folder / "viewpoint_assignments.csv")
    viewpoints = viewpoints[viewpoints["cluster_id"].isin(narrative["cluster_id"])]
    sides = viewpoints["target"].map(side)
    ukraine = sides.map(lambda side: side == (True, False))
    russia = sides.map(lambda side: side == (False, True))
    sides = pd.DataFrame({"cluster_id": viewpoints["cluster_id"], "ukraine": ukraine, "russia": russia})
    per_cluster = sides.groupby("cluster_id")[["ukraine", "russia"]].any()
    mixed = int((per_cluster["ukraine"] & per_cluster["russia"]).sum())

    generic = int(narrative["topic"].astype(str).map(generic_topic).sum())
    named = narrative["topic"].astype(str).isin(figures)
    return {
        "n_topics": len(topics),
        "figure_topic_splits": splits,
        "mixed_side_clusters": mixed,
        "generic_topic_clusters": generic,
        "named_figure_clusters": int(named.sum()),
        "memes_in_named_figure_clusters": int(narrative.loc[named, "n_memes"].sum()),
    }


COLUMNS = [
    "variant", "description", "coverage_narrative_cluster", "coverage_any_cluster",
    "n_narrative_clusters", "n_residual_clusters", "memes_without_specific_viewpoint",
    "n_topics", "named_figure_clusters", "figure_topic_splits", "mixed_side_clusters",
    "generic_topic_clusters", "largest_cluster_ratio", "median_cluster_size",
    "silhouette_original_cosine", "intra_cluster_similarity", "inter_cluster_similarity",
]


def build_table():
    figures = figure_names()
    rows = []
    folders = {name: (OUTPUT_DIR / name, DESCRIPTIONS[name]) for name in VARIANTS}
    folders.update(EARLIER_RUNS)
    for name, (folder, description) in folders.items():
        if not (folder / "metrics.csv").exists():
            print(f"skip {name}: no {folder / 'metrics.csv'}")
            continue
        metrics = pd.read_csv(folder / "metrics.csv").iloc[0].to_dict()
        rows.append({**metrics, **checks(folder, figures), "variant": name, "description": description})
    table = pd.DataFrame(rows)[COLUMNS]
    table.to_csv(OUTPUT_DIR / "ablation_table.csv", index=False)

    shown = table.copy()
    for column in ("coverage_narrative_cluster", "coverage_any_cluster", "largest_cluster_ratio"):
        shown[column] = shown[column].map(lambda v: f"{v:.0%}")
    for column in ("silhouette_original_cosine", "intra_cluster_similarity", "inter_cluster_similarity"):
        shown[column] = shown[column].map(lambda v: f"{v:.3f}")
    shown = shown.rename(columns={
        "coverage_narrative_cluster": "coverage (narrative)", "coverage_any_cluster": "coverage (any)",
        "n_narrative_clusters": "narrative clusters", "n_residual_clusters": "residual",
        "memes_without_specific_viewpoint": "memes w/o specific viewpoint", "n_topics": "topics",
        "named_figure_clusters": "named-figure clusters", "figure_topic_splits": "split figure topics",
        "mixed_side_clusters": "mixed-side clusters", "generic_topic_clusters": "generic-topic clusters",
        "largest_cluster_ratio": "largest", "median_cluster_size": "median size",
        "silhouette_original_cosine": "silhouette", "intra_cluster_similarity": "intra sim",
        "inter_cluster_similarity": "inter sim",
    })
    header = "| " + " | ".join(shown.columns) + " |"
    lines = [header, "|" + "---|" * len(shown.columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in shown.itertuples(index=False)]
    (OUTPUT_DIR / "summary.md").write_text("# MemeTT ablation (task 8)\n\n" + "\n".join(lines) + "\n",
                                           encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved: {OUTPUT_DIR / 'ablation_table.csv'}, {OUTPUT_DIR / 'summary.md'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--table-only", action="store_true", help="only rebuild the table")
    parser.add_argument("--variants", nargs="*", default=list(VARIANTS), choices=list(VARIANTS))
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not args.table_only:
        for name in args.variants:
            run_variant(name)
    build_table()


if __name__ == "__main__":
    main()
