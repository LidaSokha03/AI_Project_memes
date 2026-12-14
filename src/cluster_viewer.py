"""
HTML page to browse the clusters of one approach: every cluster with its memes.

For every cluster the page shows its size and, where the approach has them, its label:
  - MemeTT runs (viewpoint_assignments.csv exists): the narrative leaves, with the label
    (target / aspect / sentiment), the most common aspects and opinions; under every meme
    the viewpoint that put it in the cluster;
  - other approaches (clusters.csv): clusters with cluster_id >= 0, topic words if the
    approach has topics.csv (TM-FID); under every meme its OCR text.
Every meme also shows the VLM key message (one sentence on what the meme says), so the
clusters of all approaches can be read the same way.

If outputs/narratives/<approach>_*.jsonl exist (generate_narratives.py), every cluster also
shows its narratives from each file (the VLM run, the key-message baseline), and the memes
the VLM saw come first, marked "shown to the VLM".

The page links the images in data/raw by relative path, so it is small but only works
inside the project folder (images are not in git).

Usage (from the project root):
    python src/cluster_viewer.py --approach memett_ukr_v3
    python src/cluster_viewer.py --approach image_only_ukr --per-cluster 12
    python src/cluster_viewer.py --approach image_only_ukr --narratives-only   # evaluation sample
    open outputs/memett_ukr_v3/clusters.html
"""

from html import escape
from pathlib import Path
import argparse
import json
import os

import pandas as pd


PROJECT_ROOT = Path.cwd()
OUTPUTS = PROJECT_ROOT / "outputs"
METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "03_metadata_ocr.csv"
SEMANTIC_PATH = PROJECT_ROOT / "data" / "processed" / "04_semantic_v3_ukr.jsonl"
NARRATIVES_DIR = OUTPUTS / "narratives"
PER_CLUSTER = 8
MAX_TEXT = 220
RANDOM_STATE = 42

STYLE = """
body { font-family: -apple-system, system-ui, sans-serif; margin: 0 auto; max-width: 1400px; padding: 16px; color: #222; }
h1 { font-size: 22px; } .meta { color: #666; font-size: 13px; }
#filter { width: 100%; padding: 8px; font-size: 15px; margin: 8px 0 16px; box-sizing: border-box; }
.cluster { border-top: 1px solid #ddd; padding: 12px 0; }
.cluster h2 { font-size: 17px; margin: 0 0 4px; }
.info { font-size: 13px; color: #444; margin: 2px 0; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 10px; margin-top: 8px; }
.meme { background: #f7f7f7; border-radius: 6px; padding: 6px; font-size: 12px; }
.meme img { width: 100%; height: 200px; object-fit: contain; background: #fff; display: block; }
.meme .id { color: #999; font-size: 11px; } .meme .vp { color: #1a5; } .meme .km { color: #333; margin-top: 3px; }
.meme.shown { outline: 2px solid #36c; } .badge { background: #36c; color: #fff; border-radius: 3px; padding: 0 4px; font-size: 10px; }
.narr { background: #eef3fb; border-radius: 6px; padding: 8px 10px; margin: 6px 0; font-size: 14px; }
.narr.base { background: #f4f4f4; } .narr h3 { font-size: 12px; margin: 0 0 4px; color: #36c; text-transform: uppercase; }
.narr.base h3 { color: #777; } .narr ul { margin: 4px 0 0; padding-left: 18px; } .narr .type { color: #888; font-size: 11px; }
.narr .shared { color: #555; font-style: italic; } .narr .expl { color: #888; font-size: 12px; }
"""

SCRIPT = """
document.getElementById('filter').addEventListener('input', e => {
  const q = e.target.value.toLowerCase();
  document.querySelectorAll('.cluster').forEach(c => {
    c.style.display = c.dataset.search.includes(q) ? '' : 'none';
  });
});
"""


def short(text, limit=MAX_TEXT):
    text = " ".join(str(text).split()) if pd.notna(text) else ""
    return text if len(text) <= limit else text[:limit] + "…"


def key_messages():
    if not SEMANTIC_PATH.exists():
        return {}
    messages = {}
    for line in SEMANTIC_PATH.open(encoding="utf-8"):
        record = json.loads(line)
        if record["ok"]:
            messages[record["meme_id"]] = record["parsed"].get("key_message", "")
    return messages


def load_narratives(approach):
    """{source name: {cluster_id: parsed result}} for every narratives file of the approach."""
    sources = {}
    for path in sorted(NARRATIVES_DIR.glob(f"{approach}_*.jsonl")):
        name = path.stem.removeprefix(f"{approach}_")
        records = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
        sources[name] = {r["cluster_id"]: r for r in records if r["ok"]}
    # The VLM runs first, the key-message baseline last.
    return dict(sorted(sources.items(), key=lambda item: "keymessage" in item[0]))


def narrative_block(name, record):
    parsed = record["parsed"]
    baseline = "keymessage" in name
    title = "Baseline: key message of the most typical meme" if baseline else f"Narratives: {name}"
    items = []
    for claim in parsed["claims"]:
        kind = f"<span class='type'>[{escape(claim['type'])}]</span> " if claim["type"] else ""
        explainer = f"<div class='expl'>explainer: {escape(claim['explainer'])}</div>" if claim["explainer"] else ""
        items.append(f"<li>{kind}{escape(claim['narrative'])}{explainer}</li>")
    shared = "" if baseline else f"<div class='shared'>{escape(parsed['shared_content'])}"
    supporting = parsed.get("supporting_memes")
    support = parsed["support"] + (f", memes {', '.join(map(str, supporting))}" if supporting else "")
    shared += f" (support: {escape(support)})</div>" if shared and parsed["support"] else ("</div>" if shared else "")
    return f"<div class='narr{' base' if baseline else ''}'><h3>{escape(title)}</h3>{shared}<ul>{''.join(items)}</ul></div>"


def memett_clusters(folder, residual):
    leaves = pd.read_csv(folder / "leaves.csv")
    if not residual:
        leaves = leaves[~leaves["is_residual"]]
    viewpoints = pd.read_csv(folder / "viewpoint_assignments.csv")
    clusters = []
    for _, leaf in leaves.sort_values("n_memes", ascending=False).iterrows():
        members = viewpoints[viewpoints["cluster_id"] == leaf["cluster_id"]].drop_duplicates("meme_id")
        # Representatives first, in their order, then the other members.
        reps = str(leaf["representative_memes"]).split()
        members = members.assign(rank=members["meme_id"].map(lambda m: reps.index(m) if m in reps else len(reps)))
        members = members.sort_values(["rank", "meme_id"])
        clusters.append({
            "id": int(leaf["cluster_id"]),
            "title": leaf["label"],
            "size": int(leaf["n_memes"]),
            "info": [("Aspects", leaf["top_aspects"]), ("Opinions", leaf["sample_opinions"])],
            "memes": [(row["meme_id"], f"{row['target']} / {row['aspect']}: {row['opinion']}")
                      for _, row in members.iterrows()],
        })
    return clusters


def other_clusters(folder, per_cluster):
    table = pd.read_csv(folder / "clusters.csv")
    table = table[table["cluster_id"] >= 0]
    text_column = next((c for c in ["ocr_text", "ocr_raw", "ocr_clean"] if c in table.columns), None)
    topics = {}
    if (folder / "topics.csv").exists():
        topic_table = pd.read_csv(folder / "topics.csv")
        topics = dict(zip(topic_table["cluster_id"], topic_table["top_words"]))
    clusters = []
    for cluster_id, group in sorted(table.groupby("cluster_id"), key=lambda item: -len(item[1])):
        shown = group.sample(min(per_cluster, len(group)), random_state=RANDOM_STATE)
        clusters.append({
            "id": int(cluster_id),
            "title": f"cluster {cluster_id}",
            "size": len(group),
            "info": [("Topic words", topics[cluster_id])] if cluster_id in topics else [],
            "memes": [(row["meme_id"], f"OCR: {row[text_column]}" if text_column and pd.notna(row[text_column]) else "")
                      for _, row in shown.iterrows()],
        })
    return clusters


def render(approach, clusters, per_cluster, output, narratives):
    metadata = pd.read_csv(METADATA_PATH).set_index("meme_id")
    messages = key_messages()
    captions = {}
    if narratives:
        # Captions for memes the VLM saw but the sample of the cluster does not include.
        table = pd.read_csv(OUTPUTS / approach / "clusters.csv")
        column = next((c for c in ["ocr_text", "ocr_raw", "ocr_clean"] if c in table.columns), None)
        if column:
            captions = {m: f"OCR: {t}" for m, t in zip(table["meme_id"], table[column]) if pd.notna(t)}
    n_memes = sum(c["size"] for c in clusters)
    parts = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>Clusters: {escape(approach)}</title>"
             f"<style>{STYLE}</style></head><body>",
             f"<h1>Clusters: {escape(approach)}</h1>",
             f"<p class='meta'>{len(clusters)} clusters, {n_memes} memes in them (a meme can be in several MemeTT clusters). "
             f"Up to {per_cluster} memes per cluster; the green line is the viewpoint or OCR text, "
             f"the black one the VLM key message.</p>",
             "<input id='filter' placeholder='Filter clusters by label, aspect, opinion…'>"]
    for cluster in clusters:
        info = "".join(f"<p class='info'><b>{escape(name)}:</b> {escape(short(value, 600))}</p>"
                       for name, value in cluster["info"])
        records = {name: source[cluster["id"]] for name, source in narratives.items() if cluster["id"] in source}
        info += "".join(narrative_block(name, record) for name, record in records.items())
        search = " ".join([cluster["title"]] + [str(v) for _, v in cluster["info"]]
                          + [c["narrative"] for r in records.values() for c in r["parsed"]["claims"]]).lower()
        shown = next((r["memes"] for name, r in records.items() if "keymessage" not in name), [])
        caption_of = dict(cluster["memes"])
        ordered = [(m, caption_of.get(m, captions.get(m, ""))) for m in shown]
        ordered += [(m, c) for m, c in cluster["memes"] if m not in shown]
        memes = []
        for meme_id, caption in ordered[:max(per_cluster, len(shown))]:
            image = os.path.relpath(PROJECT_ROOT / metadata.loc[meme_id, "image_path"], output.parent)
            badge = " <span class='badge'>shown to the VLM</span>" if meme_id in shown else ""
            memes.append(f"<div class='meme{' shown' if badge else ''}'><a href='{escape(image)}' target='_blank'>"
                         f"<img loading='lazy' src='{escape(image)}'></a>"
                         f"<div class='id'>{escape(meme_id)}{badge}</div>"
                         f"<div class='vp'>{escape(short(caption))}</div>"
                         f"<div class='km'>{escape(short(messages.get(meme_id, '')))}</div></div>")
        parts.append(f"<div class='cluster' data-search='{escape(search)}'>"
                     f"<h2>{escape(cluster['title'])} <span class='meta'>({cluster['size']} memes)</span></h2>"
                     f"{info}<div class='grid'>{''.join(memes)}</div></div>")
    parts.append(f"<script>{SCRIPT}</script></body></html>")
    output.write_text("\n".join(parts), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--approach", required=True, help="folder in outputs/, e.g. memett_ukr_v3 or image_only_ukr")
    parser.add_argument("--per-cluster", type=int, default=PER_CLUSTER, help="memes shown per cluster")
    parser.add_argument("--residual", action="store_true", help="MemeTT: also show the residual '<topic> / other' leaves")
    parser.add_argument("--narratives-only", action="store_true", help="only clusters that have narratives")
    args = parser.parse_args()

    folder = OUTPUTS / args.approach
    if (folder / "viewpoint_assignments.csv").exists():
        clusters = memett_clusters(folder, args.residual)
    else:
        clusters = other_clusters(folder, args.per_cluster)
    narratives = load_narratives(args.approach)
    if args.narratives_only:
        with_narratives = set().union(*(source.keys() for source in narratives.values())) if narratives else set()
        clusters = [c for c in clusters if c["id"] in with_narratives]
    output = folder / "clusters.html"
    render(args.approach, clusters, args.per_cluster, output, narratives)
    if narratives:
        print(f"narratives: {', '.join(narratives)}")
    print(f"{args.approach}: {len(clusters)} clusters -> {output}")


if __name__ == "__main__":
    main()
