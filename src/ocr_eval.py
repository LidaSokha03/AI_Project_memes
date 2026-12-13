"""
OCR quality on Ukrainian memes (task 2 of FINAL_PLAN.md): CER / WER of PaddleOCR
against a hand transcription of 60 memes.

Step 1 - pick the memes and make the form:
    python src/ocr_eval.py sample
  -> data/eval/ocr_eval_sample.csv  (60 memes: 15 from each quarter of OCR confidence)
  -> data/eval/ocr_eval_form.html   (open in a browser, type the text of each meme,
                                     press "Download CSV" -> save as data/eval/ocr_eval_gold.csv)

Step 2 - score:
    python src/ocr_eval.py score
  -> outputs/ocr_eval/ocr_eval.csv      per meme: gold text, OCR text, CER, WER
  -> outputs/ocr_eval/summary.csv       mean CER / WER overall and per confidence quarter,
                                        for the raw OCR and for OCR with the Latin look-alike
                                        fix used in tmfid.py (HATO -> НАТО)

Text is compared after lower-casing, removing punctuation, links and extra spaces.
"""

from pathlib import Path
import argparse
import html
import json
import re

import pandas as pd


PROJECT_ROOT = Path.cwd()
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "03_metadata_ocr.csv"
EVAL_DIR = PROJECT_ROOT / "data" / "eval"
SAMPLE_PATH = EVAL_DIR / "ocr_eval_sample.csv"
FORM_PATH = EVAL_DIR / "ocr_eval_form.html"
GOLD_PATH = EVAL_DIR / "ocr_eval_gold.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "ocr_eval"
N_PER_BIN = 15
RANDOM_STATE = 42

HOMOGLYPHS = str.maketrans("aAbBcCeEHiIkKmMoOpPTxXyY3", "аАвВсСеЕНіІкКмМоОрРТхХуУЗ")
HOMOGLYPH_WORD = re.compile(r"\b[aAbBcCeEHiIkKmMoOpPTxXyY3]{2,}\b")
CYRILLIC = re.compile(r"[А-Яа-яІіЇїЄєҐґ]")
LATIN = re.compile(r"[A-Za-z]")


def fix_homoglyphs(text):
    if len(CYRILLIC.findall(text)) < len(LATIN.findall(text)):
        return text
    return HOMOGLYPH_WORD.sub(lambda m: m.group(0).translate(HOMOGLYPHS), text)


# Channel watermarks are skipped in the hand transcription, so they are removed from the OCR
# text too (otherwise every watermark counts as an OCR error).
WATERMARKS = re.compile(r"\b(goni|sasha mor|imgflip com|imgflip|dbmua|smeshinki net|uamemesforces|"
                        r"jodel bilder|lum4mem|dispropaganda com|bihdan|polit gumor)\b")


def normalize(text, drop_watermarks=False):
    if pd.isna(text):
        return ""
    text = str(text).lower().replace("ё", "е")
    text = re.sub(r"t\.me/\S+|https?://\S+|www\.\S+|@\w+", " ", text)
    text = re.sub(r"[^\w\s]|_", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if drop_watermarks:
        text = re.sub(r"\s+", " ", WATERMARKS.sub(" ", text)).strip()
    return text


def levenshtein(a, b):
    """Edit distance between two sequences (strings or lists of words)."""
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def error_rate(gold, predicted, words=False):
    g, p = (gold.split(), predicted.split()) if words else (gold, predicted)
    if not g:
        return 0.0 if not p else 1.0
    return levenshtein(g, p) / len(g)


def sample():
    df = pd.read_csv(DATA_PATH)
    df = df[df["dataset"] == "ukr"].copy()
    df["ocr_confidence"] = df["ocr_confidence"].fillna(0.0)
    # quarters of OCR confidence, so good and bad OCR are both represented
    df["confidence_bin"] = pd.qcut(df["ocr_confidence"].rank(method="first"), 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"])
    parts = [g.sample(n=min(N_PER_BIN, len(g)), random_state=RANDOM_STATE)
             for _, g in df.groupby("confidence_bin", observed=True)]
    # shuffle, so the bins are mixed in the form
    picked = pd.concat(parts).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    picked[["meme_id", "image_path", "confidence_bin", "ocr_confidence", "ocr_raw"]].to_csv(SAMPLE_PATH, index=False)

    items = [{"meme_id": r.meme_id, "src": "../../" + r.image_path} for r in picked.itertuples()]
    FORM_PATH.write_text(FORM_TEMPLATE.replace("__ITEMS__", json.dumps(items)), encoding="utf-8")
    print(f"{len(picked)} memes -> {SAMPLE_PATH}")
    print(picked["confidence_bin"].value_counts().sort_index().to_string())
    print(f"Open {FORM_PATH} in a browser, type the text, then save the CSV as {GOLD_PATH}")


def score():
    sample_df = pd.read_csv(SAMPLE_PATH)
    gold = pd.read_csv(GOLD_PATH, keep_default_na=False)
    df = sample_df.merge(gold[["meme_id", "gold_text"]], on="meme_id", how="inner")
    df = df[df["gold_text"].str.strip() != "SKIP"].copy()
    print(f"Memes with a transcription: {len(df)}")

    df["gold_norm"] = df["gold_text"].apply(normalize)
    df["ocr_norm"] = df["ocr_raw"].apply(lambda t: normalize(t, drop_watermarks=True))
    df["ocr_fixed_norm"] = df["ocr_raw"].fillna("").astype(str).apply(fix_homoglyphs).apply(
        lambda t: normalize(t, drop_watermarks=True))
    for name, column in [("ocr", "ocr_norm"), ("ocr_fixed", "ocr_fixed_norm")]:
        df[f"cer_{name}"] = [error_rate(g, p) for g, p in zip(df["gold_norm"], df[column])]
        df[f"wer_{name}"] = [error_rate(g, p, words=True) for g, p in zip(df["gold_norm"], df[column])]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_DIR / "ocr_eval.csv", index=False)
    # An error rate can exceed 1 when OCR adds much more text than there is (noise read as letters);
    # it is capped at 1 per meme so a few such memes do not dominate the mean. Medians are robust too.
    metrics = ["cer_ocr", "wer_ocr", "cer_ocr_fixed", "wer_ocr_fixed"]
    df[metrics] = df[metrics].clip(upper=1.0)
    by_bin = df.groupby("confidence_bin", observed=True)
    summary = pd.concat([
        df[metrics].mean().to_frame("all").T.assign(median_cer_ocr=df["cer_ocr"].median(), n=len(df)),
        by_bin[metrics].mean().join(by_bin["cer_ocr"].median().rename("median_cer_ocr")).join(by_bin.size().rename("n")),
    ]).round(3)
    summary.index.name = "confidence_bin"
    summary.to_csv(OUTPUT_DIR / "summary.csv")
    print(summary.to_string())
    print(f"\nPer meme: {OUTPUT_DIR / 'ocr_eval.csv'}")


FORM_TEMPLATE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>OCR transcription</title>
<style>
body{font-family:sans-serif;max-width:900px;margin:20px auto}
.item{border-bottom:1px solid #ccc;padding:16px 0}
img{max-width:100%;max-height:520px;display:block;margin:8px 0}
textarea{width:100%;height:80px;font-size:15px}
#bar{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:2px solid #333}
</style></head><body>
<div id="bar"><b>Type all text you see in each meme</b> (as written, any language; skip watermarks/channel names).
Empty if there is no text. Type SKIP if the image does not open.
&nbsp; <span id="count"></span> &nbsp; <button onclick="download()">Download CSV</button>
<br><small>Progress is saved in this browser automatically.</small></div>
<div id="list"></div>
<script>
const ITEMS = __ITEMS__;
const KEY = "ocr_eval_gold";
const saved = JSON.parse(localStorage.getItem(KEY) || "{}");
const list = document.getElementById("list");
ITEMS.forEach((it, i) => {
  const d = document.createElement("div"); d.className = "item";
  d.innerHTML = `<b>${i + 1}/${ITEMS.length}</b> ${it.meme_id}<img loading="lazy" src="${it.src}"><textarea data-id="${it.meme_id}"></textarea>`;
  const t = d.querySelector("textarea"); t.value = saved[it.meme_id] || "";
  t.addEventListener("input", () => { saved[it.meme_id] = t.value; localStorage.setItem(KEY, JSON.stringify(saved)); count(); });
  list.appendChild(d);
});
function count(){ document.getElementById("count").textContent = Object.values(saved).filter(v => v !== undefined).length + " / " + ITEMS.length + " touched"; }
count();
function download(){
  const q = s => '"' + String(s).replace(/"/g, '""').replace(/\\n/g, " ") + '"';
  const rows = ["meme_id,gold_text"].concat(ITEMS.map(it => q(it.meme_id) + "," + q(saved[it.meme_id] || "")));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([rows.join("\\n")], {type: "text/csv"}));
  a.download = "ocr_eval_gold.csv"; a.click();
}
</script></body></html>
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["sample", "score"])
    args = parser.parse_args()
    sample() if args.step == "sample" else score()


if __name__ == "__main__":
    main()
