"""
Canonicalization of VLM targets and aspects (step before MemeTT clustering).

The VLM writes the same target in many ways ("Путін", "Володимир Путін",
"В.В. Путін", "Путин": all Putin), so grouping memes by the raw target string splits one
narrative into many tiny groups. This script maps every target (and aspect) to a
canonical form:

  1. normalize the string (lower case, quotes, apostrophes, punctuation);
  2. names only: "<first name / initials> <Surname>" is mapped to "<Surname>" when
     that surname also occurs alone (Дональд Трамп -> трамп, i.e. Donald Trump -> Trump; В. Путін -> путін);
  3. embed the unique forms with multilingual-e5 and merge near-identical ones with
     agglomerative clustering (cosine, average linkage, a strict distance threshold).
     Proper names and common nouns are clustered separately, so "медведь" (a bear)
     is never merged with "Медведєв" (Medvedev). A form counts as a proper name when most of
     its occurrences start with a capital letter, or when it is one of the recognized public
     figures (prompt v3 passes their names in lower case, and the model copies them).
     Forms about different sides of the war are never merged either: a group is split by
     whether its forms mention Ukraine, Russia or neither, so "українські військові"
     (Ukrainian soldiers) stays apart from "російські військові" (Russian soldiers);
  4. the most frequent form of a group becomes its canonical name.

Targets that only describe who is in the picture ("чоловік в костюмі" = a man in a
suit, "жінка" = a woman, "люди" = people) are flagged as generic: they are not narrative targets and the clustering
step can down-weight or skip them.

Optional manual fixes: data/processed/target_aliases.csv with columns
form,canonical (normalized strings) is applied before step 3.

Outputs:
  - data/processed/05_viewpoints_canonical.csv: one row per viewpoint with
    target_canonical, target_group, target_is_proper, target_is_generic,
    aspect_canonical, aspect_group;
  - <report-dir>/target_groups.csv and aspect_groups.csv: groups for manual review;
  - <report-dir>/canonicalization_summary.txt.

Usage (from the project root):
    python src/semantic_canonicalize.py \\
        --viewpoints experiments/vlm_extraction/qwen2.5vl_7b_v2/04_semantic_viewpoints.csv \\
        --report-dir experiments/vlm_extraction/qwen2.5vl_7b_v2
"""

from collections import Counter
from pathlib import Path
import argparse
import re

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering


PROJECT_ROOT = Path.cwd()
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "05_viewpoints_canonical.csv"
ALIASES_PATH = PROJECT_ROOT / "data" / "processed" / "target_aliases.csv"
FIGURES_PATH = PROJECT_ROOT / "data" / "reference" / "public_figures.csv"

MODEL_NAME = "intfloat/multilingual-e5-base"
# Cosine distance below which two forms are merged. e5 similarities are high for any
# pair of short phrases (Росія / Україна, Russia / Ukraine = 0.90), so the threshold has
# to be strict: 0.08 merges spelling and inflection variants (Путін / Путин; кіт / коти,
# cat / cats) but keeps Russia, Ukraine and Ukrainians apart. 0.10 already merges Ukrainian and Russian army.
TARGET_THRESHOLD = 0.08
# Aspects are longer phrases that differ in one word ("підтримка України" /
# "підтримка російських військових": support for Ukraine / for the Russian military),
# and at 0.08 such opposites get merged, so
# aspects use a stricter threshold. Some entity swaps still remain (about 10 groups
# mix "щодо України" / "щодо Росії", about Ukraine / about Russia), so aspect_canonical is for overview only:
# the clustering step should embed the aspect text itself.
ASPECT_THRESHOLD = 0.05

# Ukrainian (and a few Russian) words that describe who is in the picture rather than
# what the meme is about: man, woman, person, people, child, girl, boy, character, figure,
# user, one, two, other, older, young, image...
GENERIC_HEADS = {
    "чоловік", "чоловіки", "чоловіка", "мужчина", "жінка", "жінки", "женщина",
    "людина", "люди", "людей", "людини", "человек", "дитина", "діти", "дитини",
    "дівчина", "дівчинка", "дівчата", "хлопець", "хлопчик", "хлопці", "персонаж",
    "персонажі", "фігура", "особа", "користувач", "один", "одна", "двоє", "два",
    "інший", "інша", "інші", "старший", "старші", "старий", "молодий", "молода", "молоді",
    "малюк", "фігурка", "зображення",
}


def normalize(text):
    # Prompt v3 lists faces as "лавров (Sergey Lavrov)", and the model sometimes copies the
    # English name in brackets into the target; drop it so the form merges with "лавров".
    text = re.sub(r"\s*\([A-Za-z .'\-]+\)", " ", str(text))
    text = text.lower()
    text = text.replace("’", "'").replace("ʼ", "'").replace("`", "'").replace("ё", "е")
    text = re.sub(r"[«»\"“”„()\[\]{}.,!?:;*]", " ", text)
    return " ".join(text.split())


def load_figure_names():
    if not FIGURES_PATH.exists():
        return set()
    return {normalize(name) for name in pd.read_csv(FIGURES_PATH)["name_uk"]}


def proper_flags(originals, normalized):
    """A normalized form is a proper name if most of its occurrences start with a capital,
    or if it is the name of a recognized public figure."""
    starts_upper = originals.astype(str).str.strip().str[:1].str.isupper()
    flags = starts_upper.groupby(normalized).mean() > 0.5
    figures = load_figure_names()
    return flags | flags.index.isin(figures)


def war_side(form):
    """Which side of the war a form mentions: Ukraine, Russia, both or neither."""
    tokens = form.split()
    ukraine = any(t.startswith("україн") for t in tokens)
    russia = any(t.startswith(("рос", "русск", "рашис")) for t in tokens)
    return ukraine, russia


def is_name_token(token):
    return token[:1].isupper() or re.fullmatch(r"[А-ЯҐЄІЇA-Z]\.?", token) is not None


def merge_name_variants(originals, normalized, counts, is_proper):
    """Map "<first name/initials> <Surname>" to "<surname>" when the surname exists alone."""
    single = {form for form in counts if is_proper.get(form, False) and " " not in form}
    original_by_form = originals.groupby(normalized).agg(lambda s: Counter(s).most_common(1)[0][0])
    mapping = {}
    for form in counts:
        tokens = form.split()
        if not is_proper.get(form, False) or not 2 <= len(tokens) <= 3:
            continue
        original_tokens = re.sub(r"[.,]", ". ", str(original_by_form[form])).split()
        # An acronym at the end is an organization, not a surname: "Армія США" (US Army) is not "США" (USA).
        if original_tokens[-1].isupper() and len(original_tokens[-1]) > 1:
            continue
        if tokens[-1] in single and all(is_name_token(t) for t in original_tokens):
            mapping[form] = tokens[-1]
    return mapping


def load_aliases():
    if not ALIASES_PATH.exists():
        return {}
    aliases = pd.read_csv(ALIASES_PATH)
    return {normalize(f): normalize(c) for f, c in zip(aliases["form"], aliases["canonical"])}


def cluster_forms(forms, counts, model, threshold, split_sides=True):
    """Group near-identical forms; returns {form: canonical form}."""
    if len(forms) == 1:
        return {forms[0]: forms[0]}
    embeddings = model.encode([f"query: {f}" for f in forms], batch_size=128,
                              normalize_embeddings=True, show_progress_bar=False)
    labels = AgglomerativeClustering(n_clusters=None, distance_threshold=threshold,
                                     metric="cosine", linkage="average").fit_predict(embeddings)
    canonical = {}
    for label in np.unique(labels):
        cluster = [f for f, l in zip(forms, labels) if l == label]
        # Average linkage can chain "російські військові" -> "військові" -> "українські
        # військові" (Russian -> soldiers -> Ukrainian soldiers); never merge across sides.
        side_of = war_side if split_sides else (lambda f: None)
        for side in {side_of(f) for f in cluster}:
            members = [f for f in cluster if side_of(f) == side]
            head = max(members, key=lambda f: (counts[f], -len(f)))
            canonical.update({f: head for f in members})
    return canonical


def canonicalize(originals, model, threshold, use_names, mode="full"):
    """Return (canonical form per row, is_proper per row).

    mode switches steps off for the ablation (task 8): "raw" keeps the normalized string,
    "no-merge" skips the embedding merge (step 3), "no-side-split" merges across war sides.
    """
    normalized = originals.map(normalize)
    counts = Counter(normalized)
    is_proper = proper_flags(originals, normalized)
    if mode == "raw":
        return normalized, normalized.map(lambda f: bool(is_proper.get(f, False)))

    pre = load_aliases() if use_names else {}
    if use_names:
        pre = {**merge_name_variants(originals, normalized, counts, is_proper), **pre}
    step = normalized.map(lambda f: pre.get(f, f))
    step_counts = Counter(step)
    step_proper = step.map(lambda f: bool(is_proper.get(f, False)))

    if mode == "no-merge":
        return step, step_proper
    mapping = {}
    for proper in (True, False):
        forms = sorted(set(step[step_proper == proper]))
        if forms:
            mapping.update(cluster_forms(forms, step_counts, model, threshold,
                                         split_sides=mode != "no-side-split"))
    return step.map(mapping), step_proper


def is_generic(form):
    return bool(form) and form.split()[0] in GENERIC_HEADS


def group_table(raw, canonical, is_proper=None):
    frame = pd.DataFrame({"raw": raw.str.strip(), "canonical": canonical})
    rows = []
    for name, group in frame.groupby("canonical"):
        members = group["raw"].value_counts()
        rows.append({
            "canonical": name,
            "n_viewpoints": len(group),
            "n_forms": len(members),
            "is_proper": bool(is_proper[group.index].iloc[0]) if is_proper is not None else None,
            "is_generic": is_generic(name),
            "forms": " | ".join(f"{f} ({c})" for f, c in members.items()),
        })
    table = pd.DataFrame(rows).sort_values("n_viewpoints", ascending=False).reset_index(drop=True)
    table.insert(0, "group", range(len(table)))
    return table


def coverage(series, top):
    return series.value_counts().head(top).sum() / len(series)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--viewpoints", required=True, help="viewpoint table from semantic_report.py")
    parser.add_argument("--report-dir", required=True, help="where to save group tables and the summary")
    parser.add_argument("--target-threshold", type=float, default=TARGET_THRESHOLD)
    parser.add_argument("--aspect-threshold", type=float, default=ASPECT_THRESHOLD)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH,
                        help="canonical viewpoint table, e.g. data/processed/05_viewpoints_canonical_v3.csv")
    parser.add_argument("--mode", choices=["full", "no-side-split", "no-merge", "raw"], default="full",
                        help="ablation (task 8): no-side-split = merge across war sides; no-merge = names "
                             "only, no embedding merge; raw = normalized strings only")
    args = parser.parse_args()

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(args.viewpoints)
    model = SentenceTransformer(MODEL_NAME)

    table["target_canonical"], table["target_is_proper"] = canonicalize(
        table["target"], model, args.target_threshold, use_names=args.mode != "raw", mode=args.mode)
    table["target_is_generic"] = table["target_canonical"].map(is_generic) & ~table["target_is_proper"]
    table["aspect_canonical"], _ = canonicalize(
        table["aspect"], model, args.aspect_threshold, use_names=False, mode=args.mode)

    targets = group_table(table["target"], table["target_canonical"], table["target_is_proper"])
    aspects = group_table(table["aspect"], table["aspect_canonical"])
    table["target_group"] = table["target_canonical"].map(dict(zip(targets["canonical"], targets["group"])))
    table["aspect_group"] = table["aspect_canonical"].map(dict(zip(aspects["canonical"], aspects["group"])))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    targets.to_csv(report_dir / "target_groups.csv", index=False)
    aspects.to_csv(report_dir / "aspect_groups.csv", index=False)

    raw_targets = table["target"].map(normalize)
    specific = table[~table["target_is_generic"]]
    lines = [
        f"Viewpoints: {len(table)}, memes: {table['meme_id'].nunique()}",
        f"Mode: {args.mode}; thresholds (cosine distance): target {args.target_threshold}, "
        f"aspect {args.aspect_threshold}",
        f"Targets: {table['target'].str.strip().nunique()} raw -> {raw_targets.nunique()} normalized "
        f"-> {table['target_canonical'].nunique()} canonical",
        f"Top-10 / top-50 canonical targets cover {coverage(table['target_canonical'], 10):.0%} / "
        f"{coverage(table['target_canonical'], 50):.0%} of viewpoints "
        f"(raw: {coverage(raw_targets, 10):.0%} / {coverage(raw_targets, 50):.0%})",
        f"Canonical targets used by a single viewpoint: {(targets['n_viewpoints'] == 1).sum()}",
        f"Generic targets (who is in the picture, not what the meme is about): "
        f"{table['target_is_generic'].mean():.0%} of viewpoints; "
        f"memes with only generic targets: "
        f"{table.groupby('meme_id')['target_is_generic'].all().sum()}",
        f"Aspects: {table['aspect'].str.strip().nunique()} raw -> {table['aspect_canonical'].nunique()} canonical",
        "",
        "Top 30 specific canonical targets (viewpoints, number of merged forms):",
    ]
    for _, row in targets[~targets["is_generic"]].head(30).iterrows():
        lines.append(f"  {row['n_viewpoints']:4d}  {row['canonical']}  ({row['n_forms']} forms)")
    text = "\n".join(lines)
    (report_dir / "canonicalization_summary.txt").write_text(text + "\n", encoding="utf-8")

    print(text)
    print(f"\nSaved: {args.output}")
    print(f"Saved: {report_dir / 'target_groups.csv'}, {report_dir / 'aspect_groups.csv'}")
    print(f"Specific (non-generic) viewpoints left for clustering: {len(specific)}")


if __name__ == "__main__":
    main()
