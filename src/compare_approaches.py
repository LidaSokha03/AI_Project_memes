"""
Compare clustering approaches in the same embedding spaces.

Each approach scores itself in its own space (its own metrics.csv), which makes the
numbers hard to compare: a method always looks good in the space it was built in.
Here every approach's labels are scored in the same three spaces:
  - image: CLIP image embeddings (outputs/image_only/image_embeddings.npy);
  - ocr_text: multilingual-e5 OCR text embeddings (outputs/text_only/text_embeddings.npy,
    memes with usable OCR text only);
  - vlm_key_message: multilingual-e5 embedding of the VLM "key_message" (one sentence
    per meme on what the meme says; cached in outputs/comparison/).

For each approach x space: coverage (share of memes in a cluster), number of clusters,
silhouette (cosine, outliers excluded) and intra / inter cluster similarity. A higher
silhouette in the vlm_key_message space means the clusters group memes that say
similar things, which is closest to "same narrative" without manual labels.
Also pairwise ARI / NMI between approaches on memes that both cluster.

Approaches are read from outputs/<name>/clusters.csv (meme_id, cluster_id; -1 = outlier).
Note: memett_adapted clusters only part of the memes, and silhouette ignores outliers,
so always read silhouette together with coverage. Two MemeTT variants are added:
memett_no_residual (the "<target> / other" bags set to -1) and memett_targets_only
(level 1 only: memes grouped by the target topic of their primary leaf).

Usage (from the project root):
    python src/compare_approaches.py                  # all memes -> outputs/comparison/
    python src/compare_approaches.py --dataset ukr    # Ukrainian memes only -> outputs/comparison/ukr/
    python src/compare_approaches.py --dataset ukr --extra-memett faces   # + the run with face names
"""

from itertools import combinations
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

sys.path.insert(0, str(Path(__file__).resolve().parent / "baselines"))
from cluster_metrics import evaluate  # noqa: E402


PROJECT_ROOT = Path.cwd()
OUTPUTS = PROJECT_ROOT / "outputs"
OUTPUT_DIR = OUTPUTS / "comparison"
SEMANTIC_PATH = PROJECT_ROOT / "data" / "processed" / "04_semantic.jsonl"
METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "03_metadata_ocr.csv"
E5_MODEL_NAME = "intfloat/multilingual-e5-base"

APPROACHES = {
    "image_only": "image_only",
    "text_only": "text_only",
    "multimodal": "multimodal",
    "memett_adapted": "memett",
}


def load_space_from_baseline(folder, file_name):
    ids = pd.read_csv(OUTPUTS / folder / "clusters.csv", usecols=["meme_id"])["meme_id"]
    embeddings = np.load(OUTPUTS / folder / file_name)
    return pd.Series(range(len(ids)), index=ids.values), embeddings


def load_key_message_space():
    ids_path = OUTPUT_DIR / "key_message_ids.csv"
    emb_path = OUTPUT_DIR / "key_message_embeddings.npy"
    if not emb_path.exists():
        records = [json.loads(line) for line in SEMANTIC_PATH.open(encoding="utf-8") if line.strip()]
        records = [r for r in records if r["ok"]]
        model = SentenceTransformer(E5_MODEL_NAME)
        embeddings = model.encode([f"query: {r['parsed']['key_message']}" for r in records],
                                  batch_size=64, normalize_embeddings=True, show_progress_bar=True)
        np.save(emb_path, embeddings.astype(np.float32))
        pd.DataFrame({"meme_id": [r["meme_id"] for r in records]}).to_csv(ids_path, index=False)
    ids = pd.read_csv(ids_path)["meme_id"]
    return pd.Series(range(len(ids)), index=ids.values), np.load(emb_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["all", "ukr", "rus"], default="all",
                        help="score only memes of this dataset (MemeTT is read from outputs/memett_<dataset>)")
    parser.add_argument("--extra-memett", nargs="*", default=[],
                        help="more MemeTT runs to compare, by tag: faces -> outputs/memett_<dataset>_faces")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result_dir = OUTPUT_DIR if args.dataset == "all" else OUTPUT_DIR / args.dataset
    result_dir.mkdir(parents=True, exist_ok=True)
    memett_folder = "memett" if args.dataset == "all" else f"memett_{args.dataset}"
    metadata = pd.read_csv(METADATA_PATH, usecols=["meme_id", "dataset"])
    keep = set(metadata["meme_id"] if args.dataset == "all"
               else metadata.loc[metadata["dataset"] == args.dataset, "meme_id"])

    spaces = {
        "image": load_space_from_baseline("image_only", "image_embeddings.npy"),
        "ocr_text": load_space_from_baseline("text_only", "text_embeddings.npy"),
        "vlm_key_message": load_key_message_space(),
    }
    folders = {**APPROACHES, "memett_adapted": memett_folder}
    labels = {name: pd.read_csv(OUTPUTS / folder / "clusters.csv", usecols=["meme_id", "cluster_id"])
              .set_index("meme_id")["cluster_id"] for name, folder in folders.items()}

    # MemeTT variants: which level of the hierarchy is coherent?
    runs = {"memett": memett_folder, **{f"memett_{tag}": f"{memett_folder}_{tag}" for tag in args.extra_memett}}
    for prefix, folder in runs.items():
        memett = pd.read_csv(OUTPUTS / folder / "clusters.csv").set_index("meme_id")
        if prefix != "memett":
            labels[f"{prefix}_adapted"] = memett["cluster_id"]
        labels[f"{prefix}_no_residual"] = memett["cluster_id"].where(~memett["is_residual"], -1)
        topic_ids = {t: i for i, t in enumerate(sorted(memett["topic"].dropna().unique()))}
        labels[f"{prefix}_targets_only"] = memett["topic"].map(topic_ids).fillna(-1).astype(int)
    # Baselines were clustered on all 4,000 memes; here their labels are scored on the subset only.
    labels = {name: series[series.index.isin(keep)] for name, series in labels.items()}

    rows = []
    for approach, series in labels.items():
        for space, (index, embeddings) in spaces.items():
            common = series.index.intersection(index.index)
            values = series.loc[common].to_numpy()
            vectors = embeddings[index.loc[common].to_numpy()]
            metrics = evaluate(vectors, vectors, values)
            metrics.pop("silhouette_umap_euclidean")
            rows.append({"approach": approach, "space": space,
                         "coverage": float((values != -1).mean()), **metrics})
    table = pd.DataFrame(rows)
    table.to_csv(result_dir / "metrics_by_space.csv", index=False)

    agreement = []
    for a, b in combinations(labels, 2):
        common = labels[a].index.intersection(labels[b].index)
        x, y = labels[a].loc[common], labels[b].loc[common]
        both = (x != -1) & (y != -1)
        agreement.append({"approach_a": a, "approach_b": b, "n_memes_both_clustered": int(both.sum()),
                          "ari": adjusted_rand_score(x[both], y[both]),
                          "nmi": normalized_mutual_info_score(x[both], y[both])})
    agreement = pd.DataFrame(agreement)
    agreement.to_csv(result_dir / "agreement.csv", index=False)

    view = table.pivot(index="approach", columns="space", values="silhouette_original_cosine")
    counts = table.drop_duplicates("approach").set_index("approach")[["n_clusters"]]
    coverage = table[table["space"] == "image"].set_index("approach")["coverage"].rename("coverage")
    pd.set_option("display.width", 160)
    print(f"Memes scored: {len(keep)} ({args.dataset})")
    print("Silhouette (cosine, outliers excluded) of each approach's clusters in each space:")
    print(pd.concat([counts, coverage, view], axis=1).round(3).to_string())
    print("\nAgreement between approaches (memes clustered by both):")
    print(agreement.round(3).to_string(index=False))
    print(f"\nSaved to {result_dir}")


if __name__ == "__main__":
    main()
