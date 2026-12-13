"""
Multilingual multimodal baseline (task 3 of FINAL_PLAN.md).

Same idea as multimodal.py (image + OCR text, averaged, then the shared UMAP + HDBSCAN),
but with Google's SigLIP 2 instead of the English-only CLIP ViT-B/32: SigLIP 2 was trained on
multilingual data (Ukrainian and Russian included), with a multilingual Gemma tokenizer
(64 text tokens). Image and text land in one 768-dim space, so they can be averaged like in
multimodal.py. (jina-clip-v2 was the first choice, but its custom code does not load with
transformers 5, while sentence-transformers here needs transformers 5.)

Runs on a laptop (Apple GPU "mps" if available, otherwise CPU); needs the images in data/raw.

Outputs (outputs/multimodal_mling_<dataset>/):
  clusters.csv, metrics.csv, cluster_examples.csv  (same format as the other baselines)
  image_embeddings.npy          one row per meme in clusters.csv
  text_embeddings.npy           one row per meme in clusters.csv (zeros if no usable text)
  multimodal_embeddings.npy, umap_embeddings.npy
  ocr_text_embeddings.npy       only memes with usable text, in the order tmfid.py uses,
                                so: python src/tmfid.py --variant adapted --embeddings <this file>

Usage (from the project root):
    python src/baselines/multimodal_mling.py              # Ukrainian memes (default)
"""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm.auto import tqdm
from transformers import AutoModel, AutoProcessor

from clustering import reduce_dimensions, cluster_embeddings
from cluster_metrics import evaluate, save_metrics, print_summary
from multimodal import clean_text, has_meaningful_text


PROJECT_ROOT = Path.cwd()
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "03_metadata_ocr.csv"
MODEL_NAME = "google/siglip2-base-patch16-256"
MAX_TEXT_TOKENS = 64   # SigLIP 2 was trained with 64 text tokens
BATCH_SIZE = 32
IMAGE_WEIGHT = 1.0
TEXT_WEIGHT = 1.0


def l2_normalize(x):
    return (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def load_data(dataset):
    df = pd.read_csv(DATA_PATH)
    if dataset != "all":
        df = df[df["dataset"] == dataset]
    df = df.copy().reset_index(drop=True)
    df["ocr_text"] = df["ocr_raw"].apply(clean_text)
    df["has_text"] = df["ocr_text"].apply(has_meaningful_text)
    df["image_path_abs"] = df["image_path"].apply(lambda p: Path(p) if Path(p).is_absolute() else PROJECT_ROOT / p)
    print(f"Memes ({dataset}): {len(df)}, with usable OCR text: {int(df['has_text'].sum())}")
    return df


def to_numpy(features):
    if not isinstance(features, torch.Tensor):
        features = features.pooler_output
    return features.float().cpu().numpy()


def encode_texts(model, processor, device, texts):
    out = []
    for start in tqdm(range(0, len(texts), BATCH_SIZE), desc="SigLIP 2 text"):
        inputs = processor(text=texts[start:start + BATCH_SIZE], padding="max_length",
                           max_length=MAX_TEXT_TOKENS, truncation=True, return_tensors="pt").to(device)
        with torch.no_grad():
            out.append(to_numpy(model.get_text_features(**inputs)))
    return l2_normalize(np.vstack(out))


def encode_images(model, processor, device, df):
    out, kept = [], []
    for start in tqdm(range(0, len(df), BATCH_SIZE), desc="SigLIP 2 images"):
        images, indices = [], []
        for index, row in df.iloc[start:start + BATCH_SIZE].iterrows():
            try:
                with Image.open(row["image_path_abs"]) as img:
                    images.append(img.convert("RGB"))
                indices.append(index)
            except Exception as error:
                print(f"skip {row['meme_id']}: {error}")
        if images:
            inputs = processor(images=images, return_tensors="pt").to(device)
            with torch.no_grad():
                out.append(to_numpy(model.get_image_features(**inputs)))
            kept.extend(indices)
    if not out:
        raise SystemExit("No images were read: are the memes in data/raw/?")
    return l2_normalize(np.vstack(out)), kept


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["all", "ukr", "rus"], default="ukr")
    args = parser.parse_args()
    output_dir = PROJECT_ROOT / "outputs" / f"multimodal_mling_{args.dataset}"
    output_dir.mkdir(parents=True, exist_ok=True)

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()
    processor = AutoProcessor.from_pretrained(MODEL_NAME)

    df = load_data(args.dataset)

    # Text of every meme with usable text, in tmfid.py's order (before any image is dropped).
    text_df = df[df["has_text"]]
    ocr_text_embeddings = encode_texts(model, processor, device, text_df["ocr_text"].tolist())
    np.save(output_dir / "ocr_text_embeddings.npy", ocr_text_embeddings)
    text_by_id = dict(zip(text_df["meme_id"], ocr_text_embeddings))

    image_embeddings, kept = encode_images(model, processor, device, df)
    df = df.loc[kept].reset_index(drop=True)
    text_embeddings = np.zeros_like(image_embeddings)
    for i, meme_id in enumerate(df["meme_id"]):
        if meme_id in text_by_id:
            text_embeddings[i] = text_by_id[meme_id]
    has_text = df["has_text"].to_numpy().astype(np.float32)

    # Weighted average in the shared space; memes without text use the image only.
    fused = l2_normalize(IMAGE_WEIGHT * image_embeddings + TEXT_WEIGHT * text_embeddings * has_text[:, None])
    reduced = reduce_dimensions(fused)
    labels = cluster_embeddings(reduced)
    df["cluster_id"] = labels
    metrics = evaluate(fused, reduced, labels)

    df.drop(columns=["image_path_abs"]).to_csv(output_dir / "clusters.csv", index=False)
    np.save(output_dir / "image_embeddings.npy", image_embeddings)
    np.save(output_dir / "text_embeddings.npy", text_embeddings)
    np.save(output_dir / "multimodal_embeddings.npy", fused)
    np.save(output_dir / "umap_embeddings.npy", reduced)
    save_metrics(output_dir, f"multimodal_mling", metrics, {
        "model": MODEL_NAME, "fusion": "mean", "image_weight": IMAGE_WEIGHT, "text_weight": TEXT_WEIGHT,
        "dataset": args.dataset})

    # 10 memes closest to each cluster centroid (no image grids: they are large; open the memes by id)
    rows = []
    for cluster_id in sorted(set(labels.tolist()) - {-1}):
        idx = np.where(labels == cluster_id)[0]
        centroid = fused[idx].mean(axis=0)
        centroid /= max(np.linalg.norm(centroid), 1e-12)
        sims = fused[idx] @ centroid
        for j in np.argsort(sims)[::-1][:10]:
            row = df.iloc[idx[j]]
            rows.append({"cluster_id": int(cluster_id), "cluster_size": len(idx), "meme_id": row["meme_id"],
                         "image_path": row["image_path"], "ocr_text": row["ocr_text"],
                         "representative_similarity": float(sims[j])})
    pd.DataFrame(rows).to_csv(output_dir / "cluster_examples.csv", index=False)

    print_summary(f"MULTILINGUAL MULTIMODAL (SigLIP 2, {args.dataset})", metrics)
    print(f"\nResults: {output_dir}")


if __name__ == "__main__":
    main()
