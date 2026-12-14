"""
MemeTT-style hierarchical clustering of VLM viewpoints.

Input: data/processed/05_viewpoints_canonical.csv (semantic_canonicalize.py), one
row per viewpoint (target, aspect, opinion, sentiment) with canonical targets.

Hierarchy:
  Level 1, target topic. Canonical targets that occur in at least
      --min-target-memes memes are topics. A rarer target joins the most similar
      topic only if the cosine similarity of the target names is at least
      --attach-sim (e5 similarities of short names are noisy: американці / українці,
      Americans / Ukrainians = 0.93, so this is strict).
  Level 2, aspect. Inside each topic the aspect phrases are clustered (agglomerative,
      complete linkage, cosine distance --aspect-threshold). Complete linkage is used
      because average linkage chains almost all aspects of a target into one cluster.
  Level 3, sentiment. Each aspect cluster is split by sentiment.

  A leaf (topic, aspect cluster, sentiment) with at least --min-leaf-memes memes is a
  narrative cluster. Smaller leaves move up: first to (topic, aspect cluster, any
  sentiment), then to the residual leaf "(topic, other)". Residual leaves are kept
  but flagged, because they are a bag of everything else said about the target.

  Long tail. Viewpoints whose target is not in any topic stay unassigned (-1) by
  default. Optionally (--tail-threshold > 0) they are clustered on their whole text
  ("target; aspect; opinion", complete linkage) and clusters with at least
  --min-leaf-memes memes become mixed-target leaves. This is off because with e5 the
  resulting groups were incoherent at every threshold tried (0.15: a 73-meme cluster
  of unrelated memes; 0.08 and 0.10: groups like "атеїсти, єжак, наливання водки", i.e. atheists,
  hedgehog, pouring vodka).

Opinions are not clustered: the VLM opinions are mostly short and vague
("негативна", "негативно ставиться": just "negative"), so they carry little signal. They are kept in
the leaf summaries for the narrative-generation step.

Generic targets (who is in the picture, e.g. "чоловік в костюмі", a man in a suit) are skipped.

Every meme gets one primary cluster for comparison with the baselines: the largest
non-residual leaf among its viewpoints, else its residual leaf, else -1.

Outputs (outputs/memett/):
  - clusters.csv: meme_id, dataset, cluster_id (primary leaf), leaf label;
  - viewpoint_assignments.csv: every viewpoint with its topic, aspect cluster and leaf;
  - leaves.csv: one row per leaf with size, ukr/rus split, top aspects and opinions,
    sentiment, representative memes (closest to the leaf centroid);
  - metrics.csv and summary.txt.

Usage (from the project root):
    python src/memett_clustering.py                  # all 4,000 memes -> outputs/memett/
    python src/memett_clustering.py --dataset ukr    # Ukrainian memes only -> outputs/memett_ukr/
    python src/memett_clustering.py --dataset ukr --viewpoints data/processed/07_viewpoints_faces.csv --tag faces
                                                     # with face names -> outputs/memett_ukr_faces/
"""

from collections import Counter
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering

sys.path.insert(0, str(Path(__file__).resolve().parent / "baselines"))
from cluster_metrics import evaluate  # noqa: E402


PROJECT_ROOT = Path.cwd()
VIEWPOINTS_PATH = PROJECT_ROOT / "data" / "processed" / "05_viewpoints_canonical.csv"
METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "03_metadata_ocr.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "memett"
MODEL_NAME = "intfloat/multilingual-e5-base"

MIN_TARGET_MEMES = 5
ATTACH_SIM = 0.93
ASPECT_THRESHOLD = 0.15
TAIL_THRESHOLD = 0.0  # 0 = long-tail clustering off (see the docstring)
MIN_LEAF_MEMES = 3
N_REPRESENTATIVES = 5


class Encoder:
    """e5 embeddings with a cache, so repeated strings are encoded once."""

    def __init__(self, name):
        self.model = SentenceTransformer(name)
        self.cache = {}

    def __call__(self, texts):
        missing = sorted({t for t in texts if t not in self.cache})
        if missing:
            vectors = self.model.encode([f"query: {t}" for t in missing], batch_size=128,
                                        normalize_embeddings=True, show_progress_bar=False)
            self.cache.update(zip(missing, vectors))
        return np.vstack([self.cache[t] for t in texts])


def agglomerative(embeddings, threshold):
    if len(embeddings) == 1:
        return np.zeros(1, dtype=int)
    return AgglomerativeClustering(n_clusters=None, distance_threshold=threshold,
                                   metric="cosine", linkage="complete").fit_predict(embeddings)


def assign_topics(viewpoints, encode, min_target_memes, attach_sim):
    memes_per_target = viewpoints.groupby("target_canonical")["meme_id"].nunique()
    topics = memes_per_target[memes_per_target >= min_target_memes].index.tolist()
    rare = memes_per_target[memes_per_target < min_target_memes].index.tolist()

    mapping = {t: t for t in topics}
    if topics and rare:
        similarity = encode(rare) @ encode(topics).T
        best = similarity.argmax(axis=1)
        for name, index, value in zip(rare, best, similarity.max(axis=1)):
            if value >= attach_sim:
                mapping[name] = topics[index]
    return viewpoints["target_canonical"].map(mapping)


SEP = "||"


def make_key(topic, aspect_cluster, sentiment):
    return f"{topic}{SEP}{aspect_cluster}{SEP}{sentiment}"


def split_key(key):
    return tuple(key.split(SEP))


def build_leaves(viewpoints, encode, args):
    """Adds aspect_cluster and leaf columns (leaf key = "topic||aspect cluster||sentiment")."""
    viewpoints = viewpoints.copy()
    viewpoints["aspect_cluster"] = -1
    viewpoints["leaf"] = None

    def n_memes(frame):
        return frame["meme_id"].nunique()

    # Topics: aspect clusters, then sentiment, with roll-up of small leaves.
    for topic, group in viewpoints[viewpoints["topic"].notna()].groupby("topic"):
        labels = agglomerative(encode(group["aspect"].tolist()), args.aspect_threshold)
        viewpoints.loc[group.index, "aspect_cluster"] = labels
        group = viewpoints.loc[group.index]
        for aspect_cluster, aspect_group in group.groupby("aspect_cluster"):
            rest = []
            for sentiment, leaf_group in aspect_group.groupby("sentiment"):
                if n_memes(leaf_group) >= args.min_leaf_memes:
                    viewpoints.loc[leaf_group.index, "leaf"] = make_key(topic, aspect_cluster, sentiment)
                else:
                    rest.append(leaf_group)
            if rest:
                rest = pd.concat(rest)
                aspect_key = aspect_cluster if n_memes(rest) >= args.min_leaf_memes else "other"
                viewpoints.loc[rest.index, "leaf"] = make_key(topic, aspect_key, "mixed")

    # Long tail: cluster the whole viewpoint text.
    tail = viewpoints[viewpoints["topic"].isna()]
    if len(tail) and args.tail_threshold > 0:
        texts = (tail["target_canonical"] + "; " + tail["aspect"] + "; " + tail["opinion"]).tolist()
        labels = agglomerative(encode(texts), args.tail_threshold)
        for label in np.unique(labels):
            members = tail[labels == label]
            if n_memes(members) >= args.min_leaf_memes:
                viewpoints.loc[members.index, "leaf"] = make_key("(mixed targets)", int(label), "mixed")
    return viewpoints


def leaf_label(key, viewpoints_in_leaf):
    topic, aspect_cluster, sentiment = split_key(key)
    if aspect_cluster == "other":
        return f"{topic} / other"
    top_aspect = viewpoints_in_leaf["aspect"].value_counts().index[0]
    if topic == "(mixed targets)":
        top_target = viewpoints_in_leaf["target_canonical"].value_counts().index[0]
        return f"{top_target} / {top_aspect} (mixed targets)"
    return f"{topic} / {top_aspect} / {sentiment}"


def summarize_leaves(viewpoints, datasets, encode):
    rows = []
    for key, group in viewpoints[viewpoints["leaf"].notna()].groupby("leaf", sort=False):
        topic, aspect_cluster, sentiment = split_key(key)
        texts = (group["target_canonical"] + "; " + group["aspect"] + "; " + group["opinion"]).tolist()
        embeddings = encode(texts)
        centroid = embeddings.mean(axis=0)
        centroid /= max(np.linalg.norm(centroid), 1e-12)
        order = np.argsort(embeddings @ centroid)[::-1]
        representatives = list(dict.fromkeys(group["meme_id"].iloc[order]))[:N_REPRESENTATIVES]
        memes = group["meme_id"].unique()
        split = Counter(datasets.get(m) for m in memes)
        rows.append({
            "leaf_key": key,
            "label": leaf_label(key, group),
            "topic": topic,
            "is_residual": aspect_cluster == "other",
            "is_mixed_target": topic == "(mixed targets)",
            "sentiment": sentiment,
            "n_memes": len(memes),
            "n_viewpoints": len(group),
            "n_ukr": split.get("ukr", 0),
            "n_rus": split.get("rus", 0),
            "sentiments": dict(group["sentiment"].value_counts()),
            "top_targets": " | ".join(f"{t} ({c})" for t, c in group["target_canonical"].value_counts().head(5).items()),
            "top_aspects": " | ".join(f"{a} ({c})" for a, c in group["aspect"].value_counts().head(5).items()),
            "sample_opinions": " | ".join(group["opinion"].iloc[order].head(5)),
            "representative_memes": " ".join(representatives),
        })
    leaves = pd.DataFrame(rows).sort_values(["is_residual", "n_memes"], ascending=[True, False]).reset_index(drop=True)
    leaves.insert(0, "cluster_id", range(len(leaves)))
    return leaves


def primary_clusters(viewpoints, leaves, metadata):
    info = leaves.set_index("leaf_key")
    assigned = viewpoints[viewpoints["leaf"].notna()].copy()
    assigned["cluster_id"] = assigned["leaf"].map(info["cluster_id"])
    assigned["is_residual"] = assigned["leaf"].map(info["is_residual"])
    assigned["size"] = assigned["leaf"].map(info["n_memes"])
    # Non-residual first, then the larger leaf.
    assigned = assigned.sort_values(["meme_id", "is_residual", "size"], ascending=[True, True, False])
    primary = assigned.drop_duplicates("meme_id").set_index("meme_id")["cluster_id"]

    clusters = metadata[["meme_id", "dataset", "image_path"]].copy()
    clusters["cluster_id"] = clusters["meme_id"].map(primary).fillna(-1).astype(int)
    by_id = leaves.set_index("cluster_id")
    clusters["cluster_label"] = clusters["cluster_id"].map(by_id["label"])
    clusters["topic"] = clusters["cluster_id"].map(by_id["topic"])
    clusters["is_residual"] = clusters["cluster_id"].map(by_id["is_residual"]).fillna(False).astype(bool)
    clusters["n_clusters_of_meme"] = clusters["meme_id"].map(assigned.groupby("meme_id")["cluster_id"].nunique()).fillna(0).astype(int)
    return clusters


def meme_text_embeddings(viewpoints, clusters, encode):
    """One vector per meme: mean of its (non-generic) viewpoint embeddings."""
    texts = viewpoints["target_canonical"] + "; " + viewpoints["aspect"] + "; " + viewpoints["opinion"]
    vectors = pd.DataFrame(encode(texts.tolist()), index=viewpoints["meme_id"].values)
    mean = vectors.groupby(level=0).mean()
    mask = clusters["meme_id"].isin(mean.index).to_numpy()
    embeddings = mean.loc[clusters.loc[mask, "meme_id"]].to_numpy(dtype=np.float32, copy=True)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings, mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-target-memes", type=int, default=MIN_TARGET_MEMES)
    parser.add_argument("--attach-sim", type=float, default=ATTACH_SIM)
    parser.add_argument("--aspect-threshold", type=float, default=ASPECT_THRESHOLD)
    parser.add_argument("--tail-threshold", type=float, default=TAIL_THRESHOLD)
    parser.add_argument("--min-leaf-memes", type=int, default=MIN_LEAF_MEMES)
    parser.add_argument("--dataset", choices=["all", "ukr", "rus"], default="all",
                        help="cluster only memes from this dataset; output goes to outputs/memett_<dataset>")
    parser.add_argument("--viewpoints", type=Path, default=VIEWPOINTS_PATH,
                        help="viewpoints table, e.g. data/processed/07_viewpoints_faces.csv (with face names)")
    parser.add_argument("--tag", default="", help="suffix of the output folder, e.g. faces -> outputs/memett_ukr_faces")
    parser.add_argument("--ids", type=Path,
                        help="csv with a meme_id column: cluster only these memes (e.g. the 300-meme sample)")
    parser.add_argument("--output-dir", type=Path, help="output folder (default: outputs/memett_<dataset>_<tag>)")
    parser.add_argument("--keep-generic", action="store_true",
                        help="ablation (task 8): keep generic targets (\"чоловік\", a man) as topics")
    args = parser.parse_args()

    run_name = "memett" if args.dataset == "all" else f"memett_{args.dataset}"
    run_name += f"_{args.tag}" if args.tag else ""
    output_dir = args.output_dir or OUTPUT_DIR.with_name(run_name)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(METADATA_PATH)
    if args.dataset != "all":
        metadata = metadata[metadata["dataset"] == args.dataset].reset_index(drop=True)
    if args.ids:
        metadata = metadata[metadata["meme_id"].isin(pd.read_csv(args.ids)["meme_id"])].reset_index(drop=True)
    datasets = dict(zip(metadata["meme_id"], metadata["dataset"]))
    all_viewpoints = pd.read_csv(args.viewpoints)
    all_viewpoints = all_viewpoints[all_viewpoints["meme_id"].isin(datasets)]
    keep = all_viewpoints["target_canonical"].notna()
    if not args.keep_generic:
        keep &= ~all_viewpoints["target_is_generic"]
    viewpoints = all_viewpoints[keep].reset_index(drop=True)
    encode = Encoder(MODEL_NAME)

    viewpoints["topic"] = assign_topics(viewpoints, encode, args.min_target_memes, args.attach_sim)
    viewpoints = build_leaves(viewpoints, encode, args)
    leaves = summarize_leaves(viewpoints, datasets, encode)
    clusters = primary_clusters(viewpoints, leaves, metadata)

    leaf_ids = leaves.set_index("leaf_key")["cluster_id"]
    viewpoints["cluster_id"] = viewpoints["leaf"].map(leaf_ids).fillna(-1).astype(int)
    viewpoints.drop(columns=["leaf"]).to_csv(output_dir / "viewpoint_assignments.csv", index=False)
    leaves.drop(columns=["leaf_key"]).to_csv(output_dir / "leaves.csv", index=False)
    clusters.to_csv(output_dir / "clusters.csv", index=False)

    # Label-free metrics in the space of the VLM viewpoint text (memes with viewpoints).
    embeddings, mask = meme_text_embeddings(viewpoints, clusters, encode)
    labels = clusters.loc[mask, "cluster_id"].to_numpy()
    metrics = evaluate(embeddings, embeddings, labels)
    metrics.pop("silhouette_umap_euclidean")  # no UMAP step here
    non_residual = set(leaves.loc[~leaves["is_residual"], "cluster_id"])
    n_memes = len(clusters)
    extra = {
        "approach": run_name.replace("memett", "memett_adapted", 1),
        "embedding_space": "vlm_viewpoints_e5",
        **{k.replace("-", "_"): v for k, v in vars(args).items()},
        "coverage_any_cluster": float((clusters["cluster_id"] != -1).mean()),
        "coverage_narrative_cluster": float(clusters["cluster_id"].isin(non_residual).mean()),
        "n_narrative_clusters": len(non_residual),
        "n_residual_clusters": int(leaves["is_residual"].sum()),
        "n_mixed_target_clusters": int(leaves["is_mixed_target"].sum()),
        "memes_without_specific_viewpoint": int(n_memes - viewpoints["meme_id"].nunique()),
    }
    pd.DataFrame([{**extra, **metrics}]).to_csv(output_dir / "metrics.csv", index=False)

    topics = viewpoints["topic"].dropna()
    lines = [
        f"Memes: {n_memes}; with a specific (non-generic) viewpoint: {viewpoints['meme_id'].nunique()}",
        f"Settings: {vars(args)}",
        f"Topics (level 1): {topics.nunique()}, covering {len(topics) / len(viewpoints):.0%} of specific viewpoints",
        f"Leaves: {len(leaves)} = {len(non_residual) - extra['n_mixed_target_clusters']} target narratives "
        f"+ {extra['n_mixed_target_clusters']} mixed-target + {extra['n_residual_clusters']} residual",
        f"Memes in a narrative cluster: {extra['coverage_narrative_cluster']:.0%}; "
        f"in any cluster (incl. residual): {extra['coverage_any_cluster']:.0%}",
        f"Memes in more than one cluster: {(clusters['n_clusters_of_meme'] > 1).sum()}",
        f"Leaf size (memes): median {leaves['n_memes'].median():.0f}, max {leaves['n_memes'].max()}",
        f"Silhouette (cosine, viewpoint space, outliers excluded): {metrics['silhouette_original_cosine']}",
        "",
        "Largest narrative clusters (memes, ukr/rus):",
    ]
    for _, row in leaves[~leaves["is_residual"]].head(30).iterrows():
        lines.append(f"  {row['n_memes']:4d}  ({row['n_ukr']}/{row['n_rus']})  {row['label']}")
    text = "\n".join(lines)
    (output_dir / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\nSaved to {output_dir}")


if __name__ == "__main__":
    main()
