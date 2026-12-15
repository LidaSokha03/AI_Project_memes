"""Human evaluation of the narratives (task 6): build annotation forms, then score them."""

from pathlib import Path
import argparse
import base64
import hashlib
import io
import itertools
import json
import random
import sys

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_narratives import results_path, RESULTS_DIR, JOBS_DIR  # noqa: E402


PROJECT_ROOT = Path.cwd()
EVAL_DIR = PROJECT_ROOT / "data" / "eval"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "eval"
METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "03_metadata_ocr.csv"
KEY_PATH = EVAL_DIR / "eval_key.csv"
MODEL = "qwen3-vl:30b-a3b-instruct"
ANNOTATORS = ["anna", "lidiia"]
N_CLUSTERS = 12
MIN_MEMES = 5
PAIRS_PER_APPROACH = 10
OVERLAP = 0.2
RANDOM_STATE = 42
IMAGE_MAX_SIDE = 700  # embedded images are downscaled to this longer side

MEMETT = "memett_ukr_v3"
OTHER_APPROACHES = ["image_only_ukr", "text_only_ukr", "multimodal_ukr", "multimodal_mling_ukr",
                    "tmfid_ukr", "tmfid_original_ukr", "hybrid_ukr"]
RELEVANCE = {"yes": 1.0, "partly": 0.5, "no": 0.0}


def systems():
    memett_jobs = JOBS_DIR / f"jobs_{MEMETT}.jsonl"
    out = [(MEMETT, MEMETT, memett_jobs, results_path(memett_jobs, MODEL)),
           (f"{MEMETT}_keymessage", MEMETT, memett_jobs, RESULTS_DIR / f"{MEMETT}_keymessage.jsonl")]
    for approach in OTHER_APPROACHES:
        jobs = JOBS_DIR / f"jobs_{approach}_sample.jsonl"
        out.append((approach, approach, jobs, results_path(jobs, MODEL)))
    return out


def read_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def short_id(*parts):
    return hashlib.sha1(":".join(map(str, parts)).encode()).hexdigest()[:8]


def embedded_image(path, max_side=IMAGE_MAX_SIDE):
    """The image as a data URI, so the form works wherever it is opened (no relative paths)."""
    with Image.open(path) as image:
        image = image.convert("RGB")
        image.thumbnail((max_side, max_side))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def evaluation_clusters(jobs_path):
    jobs = [j for j in read_jsonl(jobs_path) if j["n_memes"] >= MIN_MEMES]
    if "_sample" not in jobs_path.name and len(jobs) > N_CLUSTERS:
        jobs = random.Random(RANDOM_STATE).sample(jobs, N_CLUSTERS)
    return sorted(j["cluster_id"] for j in jobs)


def build(args):
    metadata = pd.read_csv(METADATA_PATH, usecols=["meme_id", "image_path"]).set_index("meme_id")["image_path"]
    items, missing = [], []
    for system, folder, jobs_path, narratives_path in systems():
        if not jobs_path.exists() or not narratives_path.exists():
            missing.append(f"{system}: {narratives_path.relative_to(PROJECT_ROOT)}")
            continue
        narratives = {r["cluster_id"]: r for r in read_jsonl(narratives_path) if r["ok"]}
        # The memes the VLM saw when it wrote the narrative (its 3-4 representative memes).
        shown = {j["cluster_id"]: [m["meme_id"] for m in j["memes"]] for j in read_jsonl(jobs_path)}
        for cluster_id in evaluation_clusters(jobs_path):
            if cluster_id not in narratives:
                print(f"  {system} cluster {cluster_id}: no narrative (the VLM failed), skipped")
                continue
            parsed = narratives[cluster_id]["parsed"]
            texts = list(dict.fromkeys(c["narrative"].strip() for c in parsed["claims"] if c.get("narrative")))
            item_id = short_id(system, cluster_id)
            memes = shown[cluster_id]
            items.append({"item_id": item_id, "kind": "cluster", "system": system, "cluster_id": cluster_id,
                          "narratives": texts,
                          "memes": [{"meme_id": m, "src": embedded_image(PROJECT_ROOT / metadata[m])}
                                    for m in memes]})
    if missing:
        print("No narratives yet for:\n  " + "\n  ".join(missing))
        if not args.allow_missing:
            raise SystemExit("Run task 5b first (or --allow-missing for a preview).")

    pairs = []
    for system, group in itertools.groupby(sorted(items, key=lambda i: i["system"]), key=lambda i: i["system"]):
        group = list(group)
        all_pairs = list(itertools.combinations(range(len(group)), 2))
        for a, b in random.Random(f"{RANDOM_STATE}:{system}").sample(all_pairs, min(PAIRS_PER_APPROACH, len(all_pairs))):
            pairs.append({"item_id": short_id(system, group[a]["cluster_id"], group[b]["cluster_id"]),
                          "kind": "pair", "system": system,
                          "cluster_id": f"{group[a]['cluster_id']}|{group[b]['cluster_id']}",
                          "narratives_a": group[a]["narratives"], "narratives_b": group[b]["narratives"]})

    rng = random.Random(RANDOM_STATE)
    for task_list in (items, pairs):
        order = rng.sample(range(len(task_list)), len(task_list))
        n_shared = round(OVERLAP * len(task_list))
        for rank, index in enumerate(order):
            task_list[index]["annotators"] = (ANNOTATORS if rank < n_shared
                                              else [ANNOTATORS[(rank - n_shared) % len(ANNOTATORS)]])

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"item_id": t["item_id"], "kind": t["kind"], "system": t["system"], "cluster_id": t["cluster_id"],
                   "annotators": "+".join(t["annotators"])} for t in items + pairs]).to_csv(KEY_PATH, index=False)
    for annotator in ANNOTATORS:
        tasks = [{k: v for k, v in t.items() if k not in ("system", "cluster_id", "annotators")}
                 for t in items + pairs if annotator in t["annotators"]]
        random.Random(f"{RANDOM_STATE}:{annotator}").shuffle(tasks)
        html = FORM_TEMPLATE.replace("__TASKS__", json.dumps(tasks, ensure_ascii=False)).replace("__WHO__", annotator)
        path = EVAL_DIR / f"annotation_form_{annotator}.html"
        path.write_text(html, encoding="utf-8")
        n_clusters = sum(t["kind"] == "cluster" for t in tasks)
        print(f"{annotator}: {n_clusters} clusters ({sum(len(t["memes"]) + 2 for t in tasks if t["kind"] == "cluster")} judgments) "
              f"+ {len(tasks) - n_clusters} pairs -> {path.relative_to(PROJECT_ROOT)}")
    print(f"Key: {KEY_PATH.relative_to(PROJECT_ROOT)}  ({len(items)} clusters, {len(pairs)} pairs, "
          f"{len({i['system'] for i in items})} approaches)")


def kappa(a, b, weights=None):
    from sklearn.metrics import cohen_kappa_score
    if len(a) < 2 or len(set(a) | set(b)) < 2:
        return np.nan
    return float(cohen_kappa_score(a, b, weights=weights))


def score(args):
    key = pd.read_csv(KEY_PATH)
    frames = []
    for annotator in ANNOTATORS:
        path = EVAL_DIR / f"annotations_{annotator}.csv"
        if path.exists():
            frames.append(pd.read_csv(path, dtype={"item_id": str, "meme_id": str, "value": str}))
        else:
            print(f"Missing {path.relative_to(PROJECT_ROOT)}")
    if not frames:
        raise SystemExit("No annotations yet.")
    ann = pd.concat(frames).dropna(subset=["value"])
    ann = ann[ann["value"] != ""].merge(key[["item_id", "system"]], on="item_id")
    ann["meme_id"] = ann["meme_id"].fillna("")
    ann["number"] = np.where(ann["field"] == "relevance", ann["value"].map(RELEVANCE),
                             np.where(ann["field"] == "distinct", (ann["value"] == "different").astype(float),
                                      pd.to_numeric(ann["value"], errors="coerce")))

    per_judgment = ann.groupby(["system", "field", "item_id", "meme_id"])["number"].mean().reset_index()
    table = per_judgment.pivot_table(index="system", columns="field", values="number", aggfunc="mean")
    counts = per_judgment.groupby(["system", "field"]).size().unstack(fill_value=0)
    metrics = pd.DataFrame({
        "relevance": table.get("relevance"), "accuracy": table.get("accuracy"),
        "specificity": table.get("specificity"), "distinctiveness": table.get("distinct"),
        "n_clusters": key[key["kind"] == "cluster"].groupby("system").size(),
        "n_relevance_judgments": counts.get("relevance"), "n_pairs": counts.get("distinct"),
    })
    metrics.index.name = "approach"

    wide = ann.pivot_table(index=["field", "item_id", "meme_id"], columns="annotator", values="value", aggfunc="first")
    rows = []
    for field, weights in [("relevance", None), ("accuracy", "quadratic"), ("specificity", "quadratic"),
                           ("distinct", None)]:
        if field not in wide.index.get_level_values(0) or not set(ANNOTATORS) <= set(wide.columns):
            continue
        both = wide.loc[field].dropna(subset=ANNOTATORS)
        a, b = both[ANNOTATORS[0]].tolist(), both[ANNOTATORS[1]].tolist()
        rows.append({"field": field, "n": len(both), "kappa": kappa(a, b, weights),
                     "weights": weights or "none", "raw_agreement": float(np.mean([x == y for x, y in zip(a, b)]))
                     if a else np.nan})
    agreement = pd.DataFrame(rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics.round(3).to_csv(OUTPUT_DIR / "human_metrics.csv")
    agreement.round(3).to_csv(OUTPUT_DIR / "human_agreement.csv", index=False)
    print(metrics.round(3).to_string())
    print()
    print(agreement.round(3).to_string(index=False))
    print(f"\n-> {OUTPUT_DIR / 'human_metrics.csv'}, {OUTPUT_DIR / 'human_agreement.csv'}")


FORM_TEMPLATE = """<!DOCTYPE html>
<html lang="uk"><head><meta charset="utf-8"><title>Оцінка наративів: __WHO__</title>
<style>
body{font-family:sans-serif;max-width:1100px;margin:20px auto;padding:0 12px;color:#222}
.task{border:1px solid #ccc;border-radius:8px;padding:14px;margin:18px 0}
.task.done{border-color:#2a8a3a}
.narr{background:#f3f3f8;border-radius:6px;padding:8px 12px;margin:6px 0}
.memes{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:12px;margin:10px 0}
.meme img{width:100%;max-height:260px;object-fit:contain;background:#eee;cursor:zoom-in}
.meme img.big{max-height:none;cursor:zoom-out}
label{margin-right:10px;white-space:nowrap}
.q{margin:8px 0}
#bar{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:2px solid #333;z-index:1}
details{margin:6px 0}
</style></head><body>
<div id="bar"><b>Оцінка наративів</b> (__WHO__) &nbsp; <span id="count"></span> &nbsp;
<button onclick="download()">Download CSV</button>
<small> Прогрес зберігається в цьому браузері. Наприкінці: Download CSV -> data/eval/annotations___WHO__.csv</small>
<details><summary>Інструкція</summary>
<p><b>Кластер</b>: наратив(и), які система написала для групи мемів, і меми з цієї групи, які бачила модель, коли писала наратив.
Клік по картинці збільшує її.</p>
<ul>
<li><b>Релевантність</b> (кожен мем): чи підходить цей мем під наратив (хоча б один, якщо їх кілька)?
<i>так</i> = мем каже саме це; <i>частково</i> = та сама тема або актор, але інша думка; <i>ні</i> = про інше.</li>
<li><b>Точність</b> (1–5): наскільки наратив правильно передає, що кажуть ці меми загалом.
1 = неправильно або вигадано, 3 = частково, 5 = точно.</li>
<li><b>Конкретність</b> (1–5): 1 = загальна фраза («мем висміює політику»), 3 = є актор, але дія або оцінка розмита,
5 = чіткий актор, дія або властивість і ціль.</li>
<li><b>Пара наративів</b>: чи це по суті той самий наратив (<i>однаковий</i>) чи різні (<i>різний</i>)?</li>
</ul></details></div>
<div id="list"></div>
<script>
const TASKS = __TASKS__;
const WHO = "__WHO__";
const KEY = "narrative_eval_" + WHO;
let saved = {};
try { saved = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const narr = list => list.map(n => `<div class="narr">${esc(n)}</div>`).join("") || "<div class='narr'><i>(порожньо)</i></div>";
function radios(name, options) {
  return options.map(([v, l]) => `<label><input type="radio" name="${name}" value="${v}"> ${l}</label>`).join("");
}
const scale = [1,2,3,4,5].map(v => [String(v), String(v)]);
const list = document.getElementById("list");
TASKS.forEach((t, i) => {
  const d = document.createElement("div"); d.className = "task"; d.id = "t" + t.item_id;
  if (t.kind === "cluster") {
    d.innerHTML = `<b>${i + 1}/${TASKS.length}</b> · кластер <code>${t.item_id}</code>${narr(t.narratives)}
      <div class="memes">${t.memes.map(m => `<div class="meme"><img loading="lazy" src="${m.src}" alt="${m.meme_id}">
        <div>${radios(`${t.item_id}|relevance|${m.meme_id}`, [["yes","так"],["partly","частково"],["no","ні"]])}</div></div>`).join("")}</div>
      <div class="q"><b>Точність:</b> ${radios(`${t.item_id}|accuracy|`, scale)}</div>
      <div class="q"><b>Конкретність:</b> ${radios(`${t.item_id}|specificity|`, scale)}</div>`;
  } else {
    d.innerHTML = `<b>${i + 1}/${TASKS.length}</b> · пара <code>${t.item_id}</code>
      <div><b>A</b>${narr(t.narratives_a)}</div><div><b>B</b>${narr(t.narratives_b)}</div>
      <div class="q">${radios(`${t.item_id}|distinct|`, [["same","однаковий"],["different","різний"]])}</div>`;
  }
  list.appendChild(d);
});
document.querySelectorAll("img").forEach(img => img.addEventListener("click", () => img.classList.toggle("big")));
document.querySelectorAll("input[type=radio]").forEach(r => {
  if (saved[r.name] === r.value) r.checked = true;
  r.addEventListener("change", () => { saved[r.name] = r.value;
    try { localStorage.setItem(KEY, JSON.stringify(saved)); } catch (e) {} count(); });
});
function needed(t) { return t.kind === "cluster" ? t.memes.length + 2 : 1; }
function count() {
  let done = 0, total = 0;
  TASKS.forEach(t => {
    const n = Object.keys(saved).filter(k => k.startsWith(t.item_id + "|")).length;
    done += n; total += needed(t);
    document.getElementById("t" + t.item_id).classList.toggle("done", n >= needed(t));
  });
  document.getElementById("count").textContent = done + " / " + total + " оцінок";
}
count();
function download() {
  const q = s => '"' + String(s).replace(/"/g, '""') + '"';
  const rows = ["annotator,item_id,field,meme_id,value"].concat(Object.entries(saved).map(([k, v]) => {
    const [item, field, meme] = k.split("|"); return [WHO, item, field, meme, v].map(q).join(",");
  }));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([rows.join("\\n")], {type: "text/csv"}));
  a.download = "annotations_" + WHO + ".csv"; a.click();
}
</script></body></html>
"""


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="step", required=True)
    b = sub.add_parser("build")
    b.add_argument("--allow-missing", action="store_true", help="write the forms even if some narratives are missing")
    sub.add_parser("score")
    args = parser.parse_args()
    build(args) if args.step == "build" else score(args)


if __name__ == "__main__":
    main()
