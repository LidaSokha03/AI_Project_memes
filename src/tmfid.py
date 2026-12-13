"""
TM-FID adapted to our memes: BERTopic topics on the OCR text (task 4 of FINAL_PLAN.md).

Two variants, both on the same memes (memes with usable OCR text, --dataset ukr by default):
  original - as in TM-FID: English CLIP text embeddings (77 tokens), BERTopic defaults
             (UMAP 15 neighbours, HDBSCAN min_cluster_size 10, eom), default CountVectorizer.
  adapted  - cleaned Ukrainian/Russian text (OCR Latin look-alikes turned back into Cyrillic), multilingual embeddings (multilingual-e5-base,
             or any precomputed .npy via --embeddings, e.g. jina-clip-v2 text from task 3),
             Cyrillic tokenizer with uk/ru stop words, and the same UMAP / HDBSCAN settings
             as our baselines (src/baselines/clustering.py), so it is comparable to them.

Outputs (outputs/tmfid_<dataset>/ or outputs/tmfid_original_<dataset>/):
  clusters.csv  meme_id, dataset, image_path, ocr_text, cluster_id (-1 = outlier), topic_words
  topics.csv    topic id, size, top 10 c-TF-IDF words, 3 representative OCR texts
  metrics.csv   the shared metrics (src/baselines/cluster_metrics.py)
  embeddings.npy, umap_embeddings.npy

Usage (from the project root; no GPU and no images needed):
    pip install bertopic
    python src/tmfid.py --variant original
    python src/tmfid.py --variant adapted
    python src/tmfid.py --variant adapted --embeddings outputs/multimodal_mling_ukr/text_embeddings.npy
"""

from pathlib import Path
import argparse
import re
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT / "src" / "baselines"))

from clustering import UMAP_PARAMS, HDBSCAN_PARAMS, RANDOM_STATE  # noqa: E402
from cluster_metrics import evaluate, save_metrics, print_summary  # noqa: E402
from text_only import clean_text, has_meaningful_text  # noqa: E402

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "03_metadata_ocr.csv"
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
E5_MODEL_NAME = "intfloat/multilingual-e5-base"

# BERTopic's own defaults, used by the "original" variant
ORIGINAL_UMAP = {"n_neighbors": 15, "n_components": 5, "min_dist": 0.0, "metric": "cosine",
                 "random_state": RANDOM_STATE}
ORIGINAL_HDBSCAN = {"min_cluster_size": 10, "metric": "euclidean",
                    "cluster_selection_method": "eom", "prediction_data": True}

# Short uk + ru stop-word list (function words, pronouns, meme filler, watermark words).
STOP_WORDS = set("""
і й та а але або чи що як це той ця ці цей там тут так ні не ну же ж би б бо від до на в у з із зі
за по про при для без під над між через коли де хто чого чому який яка яке які його її їх їм йому
мене мені мій моя моє мої ти тебе тобі твій твоя ми нас нам наш наша ви вас вам ваш він вона воно
вони є був була було були буде бути вже ще теж також тільки лише дуже все всі весь вся щось хтось
ось от ага так-так ще-раз просто треба можна може навіть хоча тому якщо поки після перед раз два
и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только ее мне было
вот от меня еще нет о из ему теперь когда даже ну вдруг ли если уже или ни быть был него до вас
нибудь опять уж вам ведь там потом себя ничего ей может они тут где есть надо ней для мы тебя их
чем была сам чтоб без будто чего раз тоже себе под будет ж тогда кто этот того потому этого какой
совсем ним здесь этом один почти мой тем чтобы нее сейчас были куда зачем всех никогда можно при
наконец два об другой хоть после над больше тот через эти нас про всего них какая много разве три
эту моя впрочем хорошо свою этой перед иногда лучше чуть том нельзя такой им более всегда конечно
всю между это эта
t me tg telegram channel com https http www
goni gcni sasha mor ino net news канал
""".split())
TOKEN_PATTERN = r"(?u)\b[^\W\d_]{3,}\b"   # words of 3+ letters (Latin or Cyrillic), no digits

# PaddleOCR often reads Cyrillic words made only of Latin-looking letters in Latin:
# "НАТО" -> "HATO", "СВО" -> "CBO", "Москва" -> "Mockba". In a mostly Cyrillic text such a word
# is turned back into Cyrillic (adapted variant only), so it matches the correctly read words.
HOMOGLYPHS = str.maketrans("aAbBcCeEHiIkKmMoOpPTxXyY3", "аАвВсСеЕНіІкКмМоОрРТхХуУЗ")
HOMOGLYPH_WORD = re.compile(r"\b[aAbBcCeEHiIkKmMoOpPTxXyY3]{2,}\b")
CYRILLIC = re.compile(r"[А-Яа-яІіЇїЄєҐґ]")
LATIN = re.compile(r"[A-Za-z]")


def fix_homoglyphs(text):
    if len(CYRILLIC.findall(text)) < len(LATIN.findall(text)):
        return text   # a mostly English meme: leave it as it is
    return HOMOGLYPH_WORD.sub(lambda m: m.group(0).translate(HOMOGLYPHS), text)


def load_data(dataset):
    df = pd.read_csv(DATA_PATH)
    if dataset != "all":
        df = df[df["dataset"] == dataset]
    df = df.copy()
    df["ocr_text"] = df["ocr_raw"].apply(clean_text)
    df = df[df["ocr_text"].apply(has_meaningful_text)].reset_index(drop=True)
    print(f"Memes with usable OCR text ({dataset}): {len(df)}")
    return df


def clip_text_embeddings(texts):
    import torch
    from transformers import CLIPModel, CLIPProcessor
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(device).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
    out = []
    for start in range(0, len(texts), 64):
        inputs = processor(text=texts[start:start + 64], return_tensors="pt", padding=True,
                           truncation=True, max_length=77).to(device)
        with torch.no_grad():
            features = model.get_text_features(**inputs)
            if not isinstance(features, torch.Tensor):
                features = features.pooler_output
            features = features / features.norm(dim=-1, keepdim=True)
        out.append(features.cpu().numpy())
    return np.vstack(out).astype(np.float32)


def e5_embeddings(texts):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(E5_MODEL_NAME)
    return model.encode(["passage: " + t for t in texts], batch_size=64, show_progress_bar=True,
                        convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["original", "adapted"], required=True)
    parser.add_argument("--dataset", choices=["all", "ukr", "rus"], default="ukr")
    parser.add_argument("--embeddings", help="adapted only: precomputed .npy, rows in the order of "
                                             "the memes with usable OCR text (see load_data)")
    args = parser.parse_args()

    import hdbscan
    import umap
    from bertopic import BERTopic
    from bertopic.dimensionality import BaseDimensionalityReduction
    from sklearn.feature_extraction.text import CountVectorizer

    name = "tmfid" if args.variant == "adapted" else "tmfid_original"
    output_dir = PROJECT_ROOT / "outputs" / f"{name}_{args.dataset}"
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(args.dataset)
    if args.variant == "adapted":
        df["ocr_text"] = df["ocr_text"].apply(fix_homoglyphs)
    texts = df["ocr_text"].tolist()

    if args.variant == "original":
        embeddings = clip_text_embeddings(texts)
        umap_params, hdbscan_params = ORIGINAL_UMAP, ORIGINAL_HDBSCAN
        vectorizer = CountVectorizer()
        encoder = CLIP_MODEL_NAME
        language = "english"    # BERTopic default: drops every non-Latin character from the topic words
    else:
        if args.embeddings:
            embeddings = np.load(args.embeddings).astype(np.float32)
            if len(embeddings) != len(df):
                raise SystemExit(f"{args.embeddings} has {len(embeddings)} rows, expected {len(df)}")
            embeddings /= np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)
            encoder = args.embeddings
        else:
            embeddings = e5_embeddings(texts)
            encoder = E5_MODEL_NAME
        umap_params, hdbscan_params = UMAP_PARAMS, {**HDBSCAN_PARAMS, "prediction_data": True}
        vectorizer = CountVectorizer(lowercase=True, token_pattern=TOKEN_PATTERN,
                                     stop_words=sorted(STOP_WORDS), min_df=5)
        language = "multilingual"   # keeps Cyrillic in the topic words

    # UMAP is run here (not inside BERTopic) so the same reduced vectors feed the shared metrics.
    reduced = umap.UMAP(**umap_params).fit_transform(embeddings)
    topic_model = BERTopic(umap_model=BaseDimensionalityReduction(),
                           hdbscan_model=hdbscan.HDBSCAN(**hdbscan_params),
                           vectorizer_model=vectorizer, language=language,
                           calculate_probabilities=False)
    labels, _ = topic_model.fit_transform(texts, embeddings=reduced)
    labels = np.asarray(labels)

    words = {t: ", ".join(w for w, _ in (topic_model.get_topic(t) or [])[:10])
             for t in set(labels.tolist())}
    df["cluster_id"] = labels
    df["topic_words"] = df["cluster_id"].map(words)
    df[["meme_id", "dataset", "image_path", "ocr_text", "cluster_id", "topic_words"]].to_csv(
        output_dir / "clusters.csv", index=False)

    info = topic_model.get_topic_info()
    info["top_words"] = info["Topic"].map(words)
    info["examples"] = info["Representative_Docs"].apply(
        lambda docs: " || ".join(docs[:3]) if isinstance(docs, list) else "")
    info[["Topic", "Count", "top_words", "examples"]].rename(
        columns={"Topic": "cluster_id", "Count": "size"}).to_csv(output_dir / "topics.csv", index=False)

    np.save(output_dir / "embeddings.npy", embeddings)
    np.save(output_dir / "umap_embeddings.npy", reduced)
    metrics = evaluate(embeddings, reduced, labels)
    save_metrics(output_dir, name, metrics, {"variant": args.variant, "encoder": encoder,
                                             "umap_used": str(umap_params), "hdbscan_used": str(hdbscan_params)})
    print_summary(f"TM-FID ({args.variant}, {args.dataset})", metrics)
    print(f"\nResults: {output_dir}")
    print(info[["Topic", "Count", "top_words"]].head(15).to_string(index=False))


if __name__ == "__main__":
    main()
