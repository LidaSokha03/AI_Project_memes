"""
Recognize public figures in memes by matching faces against the reference gallery.

For every meme: detect faces (InsightFace RetinaFace), embed them (ArcFace), and compare
each face with the gallery built by build_face_gallery.py. A person's score for a face
is the mean of the two highest similarities to that person's gallery faces (more robust
than a single photo). The face gets the best person's name if
  score >= --threshold  and  score - second best person's score >= --margin,
otherwise it stays unknown. Anyone not in the gallery should stay unknown: this is what
the plain CLIP approach could not do (it named Konashenkov "Gerasimov" at 0.86).

Detection is the slow part, so faces and embeddings are cached; --rescore only re-applies
the threshold to the cached faces.

Outputs:
  - data/processed/06_faces.csv: one row per detected face (meme_id, bbox, det_score,
    best / second person and scores, assigned name or empty);
  - data/processed/06_faces_per_meme.csv: meme_id, n_faces, figures (recognized names,
    largest face first);
  - outputs/faces/face_embeddings.npy: cache (not in git);
  - outputs/faces/review.html: recognized face crops grouped by person, for checking by eye.

Weak check printed at the end: memes whose OCR text names exactly one gallery person
(the text does not prove the face is that person, so this is only a rough proxy).

Usage (from the project root):
    python src/recognize_faces.py --dataset ukr
    python src/recognize_faces.py --dataset ukr --rescore --threshold 0.45
"""

from pathlib import Path
import argparse
import base64
import html
import io
import json
import re

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

from face_utils import detect_faces, load_face_model


PROJECT_ROOT = Path.cwd()
METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "03_metadata_ocr.csv"
REFERENCE_DIR = PROJECT_ROOT / "data" / "reference"
FACES_PATH = PROJECT_ROOT / "data" / "processed" / "06_faces.csv"
PER_MEME_PATH = PROJECT_ROOT / "data" / "processed" / "06_faces_per_meme.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "faces"
CACHE_PATH = OUTPUT_DIR / "face_embeddings.npy"

THRESHOLD = 0.35  # chosen by checking face crops: about 80% correct at 0.35-0.45, almost all above 0.45
MARGIN = 0.05
TOP_K = 2


def load_gallery():
    index = pd.read_csv(REFERENCE_DIR / "gallery_index.csv")
    embeddings = np.load(REFERENCE_DIR / "gallery_embeddings.npy")
    people = sorted(index["name_uk"].unique())
    return index, embeddings, people


def person_scores(face_embeddings, index, gallery, people):
    """(n_faces, n_people) matrix: mean of the TOP_K best similarities per person."""
    similarity = face_embeddings @ gallery.T
    scores = np.zeros((len(face_embeddings), len(people)), dtype=np.float32)
    for j, person in enumerate(people):
        columns = np.where(index["name_uk"].to_numpy() == person)[0]
        top = np.sort(similarity[:, columns], axis=1)[:, ::-1][:, :TOP_K]
        scores[:, j] = top.mean(axis=1)
    return scores


def detect_all(metadata):
    app = load_face_model()
    rows, vectors = [], []
    for _, meme in tqdm(metadata.iterrows(), total=len(metadata), desc="Detecting faces"):
        try:
            faces = detect_faces(app, PROJECT_ROOT / meme["image_path"])
        except Exception as error:
            tqdm.write(f"{meme['meme_id']}: {error}")
            continue
        for k, (bbox, score, embedding) in enumerate(faces):
            rows.append({"meme_id": meme["meme_id"], "dataset": meme["dataset"], "face_index": k,
                         "bbox": json.dumps(bbox), "det_score": round(score, 3),
                         "face_area": (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])})
            vectors.append(embedding)
    faces = pd.DataFrame(rows)
    embeddings = np.vstack(vectors) if vectors else np.zeros((0, 512), dtype=np.float32)
    return faces, embeddings


def assign(faces, embeddings, threshold, margin):
    index, gallery, people = load_gallery()
    scores = person_scores(embeddings, index, gallery, people)
    order = np.argsort(scores, axis=1)[:, ::-1]
    best, second = order[:, 0], order[:, 1]
    rows = np.arange(len(faces))
    faces = faces.copy()
    faces["best_name"] = [people[i] for i in best]
    faces["best_score"] = scores[rows, best].round(3)
    faces["second_name"] = [people[i] for i in second]
    faces["second_score"] = scores[rows, second].round(3)
    accepted = (faces["best_score"] >= threshold) & (faces["best_score"] - faces["second_score"] >= margin)
    faces["name"] = faces["best_name"].where(accepted, "")
    return faces


def per_meme(faces, metadata):
    named = faces[faces["name"] != ""].sort_values("face_area", ascending=False)
    figures = named.groupby("meme_id")["name"].agg(lambda s: "; ".join(dict.fromkeys(s)))
    table = metadata[["meme_id", "dataset"]].copy()
    table["n_faces"] = table["meme_id"].map(faces.groupby("meme_id").size()).fillna(0).astype(int)
    table["figures"] = table["meme_id"].map(figures).fillna("")
    return table


def normalize_name(text):
    for a, b in {"і": "и", "ї": "и", "є": "е", "ґ": "г", "ё": "е", "'": "", "’": ""}.items():
        text = text.replace(a, b)
    return text


def weak_check(table, metadata):
    """Memes whose OCR mentions exactly one gallery person: is that person recognized?"""
    figures = pd.read_csv(REFERENCE_DIR / "public_figures.csv")
    # Longest word of the name; a 5-letter prefix covers inflection and ukr/rus spelling
    # (путін / путина, Putin in Ukrainian / in Russian). Short names must match as whole words, otherwise "ин" from
    # "кім чен ин" (Kim Jong Un) or "маск" (Musk) would match ordinary words.
    patterns = {}
    for name in figures["name_uk"]:
        word = normalize_name(max(name.split(), key=len))
        if len(word) >= 5:
            patterns[name] = re.compile(r"\b" + re.escape(word[:5]))
        else:
            patterns[name] = re.compile(r"\b" + re.escape(normalize_name(name)) + r"\w{0,2}\b")
    ocr = metadata.set_index("meme_id")["ocr_raw"].fillna("").str.lower().map(normalize_name)
    mentioned = {m: [n for n, p in patterns.items() if p.search(text)] for m, text in ocr.items()}
    single = {m: v[0] for m, v in mentioned.items() if len(v) == 1}
    sample = table[table["meme_id"].isin(single) & (table["n_faces"] > 0)].copy()
    sample["figures"] = sample["figures"].fillna("")
    sample["mentioned"] = sample["meme_id"].map(single)
    sample["found"] = [m in f.split("; ") for m, f in zip(sample["mentioned"], sample["figures"])]
    sample["other"] = [bool(f) and m not in f.split("; ") for m, f in zip(sample["mentioned"], sample["figures"])]
    return sample


def crop_base64(path, bbox, size=96):
    with Image.open(path) as image:
        x1, y1, x2, y2 = bbox
        pad = int(0.25 * (x2 - x1))
        crop = image.convert("RGB").crop((max(0, x1 - pad), max(0, y1 - pad), x2 + pad, y2 + pad))
        crop.thumbnail((size, size))
        buffer = io.BytesIO()
        crop.save(buffer, format="JPEG", quality=80)
    return base64.b64encode(buffer.getvalue()).decode()


def write_review(faces, metadata, path, per_person=40):
    paths = metadata.set_index("meme_id")["image_path"]
    parts = ['<!DOCTYPE html><html lang="uk"><head><meta charset="utf-8"><title>Recognized faces</title>',
             "<style>body{font-family:sans-serif;margin:20px}figure{display:inline-block;margin:4px;"
             "text-align:center;font-size:11px;width:104px}img{width:96px;height:96px;object-fit:cover}"
             "h2{margin-top:28px}</style></head><body><h1>Recognized faces</h1>"
             "<p>Each crop shows the meme id and the score. Wrong names point to a threshold or gallery problem.</p>"]
    named = faces[faces["name"] != ""]
    for name, group in named.groupby("name"):
        group = group.sort_values("best_score")
        parts.append(f"<h2>{html.escape(name)} ({len(group)} faces; lowest scores first)</h2>")
        for _, face in group.head(per_person).iterrows():
            uri = crop_base64(PROJECT_ROOT / paths[face["meme_id"]], json.loads(face["bbox"]))
            parts.append(f'<figure><img src="data:image/jpeg;base64,{uri}"><figcaption>'
                         f'{face["meme_id"]}<br>{face["best_score"]:.2f}</figcaption></figure>')
    parts.append("</body></html>")
    path.write_text("".join(parts), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["all", "ukr", "rus"], default="all")
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    parser.add_argument("--margin", type=float, default=MARGIN)
    parser.add_argument("--rescore", action="store_true", help="reuse cached faces, only re-apply the threshold")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(METADATA_PATH)
    if args.dataset != "all":
        metadata = metadata[metadata["dataset"] == args.dataset].reset_index(drop=True)

    if args.rescore:
        faces = pd.read_csv(FACES_PATH)
        embeddings = np.load(CACHE_PATH)
    else:
        faces, embeddings = detect_all(metadata)
        np.save(CACHE_PATH, embeddings)
    # Keep cache rows aligned with the faces of the selected dataset.
    mask = faces["meme_id"].isin(metadata["meme_id"]).to_numpy()
    faces, embeddings = faces[mask].reset_index(drop=True), embeddings[mask]

    faces = assign(faces, embeddings, args.threshold, args.margin)
    faces.to_csv(FACES_PATH, index=False)
    table = per_meme(faces, metadata)
    table.to_csv(PER_MEME_PATH, index=False)
    write_review(faces, metadata, OUTPUT_DIR / "review.html")

    with_faces = (table["n_faces"] > 0).sum()
    with_named = (table["figures"] != "").sum()
    counts = faces.loc[faces["name"] != "", "name"].value_counts()
    print(f"Memes: {len(table)}; with a face: {with_faces}; with a recognized public figure: {with_named}")
    print(f"Faces: {len(faces)}; recognized: {(faces['name'] != '').sum()} "
          f"(threshold {args.threshold}, margin {args.margin})")
    print("Most frequent: " + ", ".join(f"{n} ({c})" for n, c in counts.head(15).items()))
    sample = weak_check(table, metadata)
    print(f"\nWeak check, {len(sample)} memes whose OCR names one gallery person and that have a face:")
    print(f"  that person recognized: {sample['found'].mean():.0%}; "
          f"only someone else recognized: {sample['other'].mean():.0%}; "
          f"nobody recognized: {1 - sample['found'].mean() - sample['other'].mean():.0%}")
    print(f"\nSaved: {FACES_PATH}, {PER_MEME_PATH}, {OUTPUT_DIR / 'review.html'}")


if __name__ == "__main__":
    main()
