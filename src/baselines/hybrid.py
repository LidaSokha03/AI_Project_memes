"""Hybrid clustering (task 12): e5 key-message embedding + SigLIP 2 image embedding."""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

from clustering import reduce_dimensions, cluster_embeddings
from cluster_metrics import evaluate, save_metrics, print_summary


PROJECT_ROOT = Path.cwd()
SEMANTIC_PATH = PROJECT_ROOT / "data" / "processed" / "04_semantic_v3_ukr.jsonl"
E5_MODEL_NAME = "intfloat/multilingual-e5-base"
IMAGE_MODEL_NAME = "google/siglip2-base-patch16-256"


def l2_normalize(x):
    return (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def load_key_messages(path):
    messages = {}
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        record = json.loads(line)
        text = ((record.get("parsed") or {}).get("key_message") or "").strip() if record.get("ok") else ""
        if text:
            messages[record["meme_id"]] = text
    return messages


def key_message_embeddings(meme_ids, messages, cache_path):
    if cache_path.exists():
        cached = np.load(cache_path)
        if cached.shape[0] == len(meme_ids):
            return cached
    from sentence_transformers import SentenceTransformer
    has = [m in messages for m in meme_ids]
    model = SentenceTransformer(E5_MODEL_NAME)
    encoded = model.encode([f"query: {messages[m]}" for m, h in zip(meme_ids, has) if h],
                           batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    out = np.zeros((len(meme_ids), encoded.shape[1]), dtype=np.float32)
    out[np.array(has)] = encoded
    np.save(cache_path, out)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["ukr"], default="ukr",
                        help="only the Ukrainian memes have v3 key messages")
    parser.add_argument("--text-weight", type=float, default=1.0)
    parser.add_argument("--image-weight", type=float, default=1.0)
    args = parser.parse_args()

    image_dir = PROJECT_ROOT / "outputs" / f"multimodal_mling_{args.dataset}"
    output_dir = PROJECT_ROOT / "outputs" / f"hybrid_{args.dataset}"
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(image_dir / "clusters.csv").drop(columns=["cluster_id"])
    image_embeddings = l2_normalize(np.load(image_dir / "image_embeddings.npy"))
    assert len(df) == len(image_embeddings), "image embeddings do not match clusters.csv"

    messages = load_key_messages(SEMANTIC_PATH)
    meme_ids = df["meme_id"].tolist()
    text_embeddings = key_message_embeddings(meme_ids, messages, output_dir / "key_message_embeddings.npy")
    has_message = np.array([m in messages for m in meme_ids])
    print(f"Memes: {len(df)}, with a key message: {int(has_message.sum())}")

    fused = l2_normalize(np.hstack([np.sqrt(args.text_weight) * text_embeddings,
                                    np.sqrt(args.image_weight) * image_embeddings]))
    reduced = reduce_dimensions(fused)
    labels = cluster_embeddings(reduced)
    df["key_message"] = [messages.get(m, "") for m in meme_ids]
    df["cluster_id"] = labels
    metrics = evaluate(fused, reduced, labels)

    df.to_csv(output_dir / "clusters.csv", index=False)
    np.save(output_dir / "hybrid_embeddings.npy", fused)
    np.save(output_dir / "umap_embeddings.npy", reduced)
    save_metrics(output_dir, "hybrid", metrics, {
        "text_model": E5_MODEL_NAME, "image_model": IMAGE_MODEL_NAME, "fusion": "concat",
        "text_weight": args.text_weight, "image_weight": args.image_weight, "dataset": args.dataset})

    rows = []
    for cluster_id in sorted(set(labels.tolist()) - {-1}):
        idx = np.where(labels == cluster_id)[0]
        centroid = fused[idx].mean(axis=0)
        centroid /= max(np.linalg.norm(centroid), 1e-12)
        sims = fused[idx] @ centroid
        for j in np.argsort(sims)[::-1][:10]:
            row = df.iloc[idx[j]]
            rows.append({"cluster_id": int(cluster_id), "cluster_size": len(idx), "meme_id": row["meme_id"],
                         "image_path": row["image_path"], "key_message": row["key_message"],
                         "ocr_text": row["ocr_text"], "representative_similarity": float(sims[j])})
    pd.DataFrame(rows).to_csv(output_dir / "cluster_examples.csv", index=False)

    print_summary(f"HYBRID (key message + image, {args.dataset})", metrics)
    print(f"\nResults: {output_dir}")


if __name__ == "__main__":
    main()
