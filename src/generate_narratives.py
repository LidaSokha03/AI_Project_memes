"""
Generate one narrative per cluster: keyword cluster -> claims -> narratives.

Follows the team's "Narratives methodology" framework (keyword clusters -> claims -> narratives): a VLM looks at a few representative memes
of a cluster (images + OCR + recognized public figures + the cluster's label) and writes
1-3 claims (what the memes assert), each turned into a narrative of one of two types:
  - action:    Actor -> Action -> Target Actor -> Explainer
  - attribute: Actor -> Attribute -> Explainer
The framework's rules are in the prompt: no unsupported intent or causality, the explainer
only when the memes support it, keep ambiguity. This is also the proposal's plan B for
"narratives too generic": the VLM sees several images and their text, not only category names.

Two steps, because the second needs a GPU:
  1. prepare (CPU, locally): pick representative memes for every cluster and write a jobs file.
     Representatives = the memes closest to the cluster centroid in the e5 key-message space
     (one shared space, so every approach is treated the same) + 1 diverse meme (MMR).
  2. run (GPU, Kaggle notebook 05_narratives_kaggle.ipynb): send each job to the VLM via
     Ollama; results are appended after every cluster, so a stopped run resumes.

Baseline without a model (CPU): the "narrative" of a cluster is the VLM key message of its
most typical meme (the first representative, closest to the centroid). It is written in the
same format as the VLM results, so the human evaluation treats both the same; it shows
what the claims -> narratives generation adds over picking one meme's summary.

Clusters are read from outputs/<approach>/:
  - MemeTT runs (viewpoint_assignments.csv exists): a cluster = a leaf; its members are the
    memes with a viewpoint in it, and the label (target / aspect / sentiment) and the most
    common opinions are given to the VLM. Residual "<topic> / other" leaves are skipped;
  - other approaches (clusters.csv only): a cluster = cluster_id >= 0, no label.

Usage (from the project root):
    # all narrative clusters of the MemeTT run on the v3 extraction
    python src/generate_narratives.py prepare --approach memett_ukr_v3
    # 12 random clusters with >= 5 memes, for the human evaluation of another approach
    python src/generate_narratives.py prepare --approach image_only_ukr --sample 12
    # GPU step (normally in the Kaggle notebook)
    python src/generate_narratives.py run --jobs data/narratives/jobs_memett_ukr_v3.jsonl --model qwen3-vl:30b-a3b-instruct
    # baseline: the key message of the most typical meme (CPU, seconds)
    python src/generate_narratives.py baseline --jobs data/narratives/jobs_memett_ukr_v3.jsonl
"""

from pathlib import Path
import argparse
import base64
import io
import json
import re
import time

import numpy as np
import pandas as pd
import requests
from PIL import Image
from tqdm.auto import tqdm


PROJECT_ROOT = Path.cwd()
METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "03_metadata_ocr.csv"
FACES_PATH = PROJECT_ROOT / "data" / "processed" / "06_faces.csv"
KEY_MESSAGE_IDS = PROJECT_ROOT / "outputs" / "comparison" / "key_message_ids.csv"
KEY_MESSAGE_EMBEDDINGS = PROJECT_ROOT / "outputs" / "comparison" / "key_message_embeddings.npy"
SEMANTIC_PATH = PROJECT_ROOT / "data" / "processed" / "04_semantic_v3_ukr.jsonl"   # key messages for the baseline
BASELINE_NAME = "keymessage"
OUTPUTS = PROJECT_ROOT / "outputs"
JOBS_DIR = PROJECT_ROOT / "data" / "narratives"         # packed into the Kaggle bundle
RESULTS_DIR = PROJECT_ROOT / "outputs" / "narratives"

OLLAMA_URL = "http://localhost:11434/api/chat"
N_REPRESENTATIVES = 4
MMR_LAMBDA = 0.5          # last representative: balance between typical and different
MIN_CLUSTER_MEMES = 5     # for --sample
FACE_MIN_SCORE = 0.45     # same as prompt v3: only confident face matches are passed
MAX_OCR_CHARS = 300
MAX_IMAGE_SIDE = 512
REQUEST_TIMEOUT = 600
MAX_ATTEMPTS = 2
RANDOM_STATE = 42
# The memes are Ukrainian, so the model answers in Ukrainian and the examples inside
# the prompt are Ukrainian too; everything else in the prompt is English.
OUTPUT_LANGUAGE = "Ukrainian"
TYPES = {"action", "attribute"}
# Version of the narrative prompt, part of the result file name, so a new prompt never resumes
# from the results of the old one. p1: first run; p2: no cause without an explainer, claims about
# actors instead of pictures, surnames only, supporting memes listed one by one.
PROMPT_VERSION = "p2"

PROMPT = """You are analysing a cluster of internet memes from Ukrainian Telegram channels. The memes were grouped together because they seem to share a narrative. You see <<N>> representative memes of the cluster (images in this order), with their OCR text and the public figures recognized on them by a face-recognition model.

<<MEMES>>
<<LABEL>>
Task, in two steps:
1. Claims: write 1-3 claims. A claim is a concrete statement that the memes make about the real world (politics, the war, society): who or what is involved, what they do or what they are like, whom it affects, in what context. A claim must be supported by at least two of the memes. Fewer strong claims are better than three weak ones: write one claim if only one is supported.
2. Narratives: turn every claim into one narrative of one of two types:
   - "action": Actor -> Action -> Target Actor -> Explainer. Use it when the claim describes what an actor does to another actor or entity. Example: actor "росія", action "руйнує", target actor "україна", explainer "атаками на енергетичну інфраструктуру"; narrative "Росія руйнує Україну атаками на енергетичну інфраструктуру."
   - "attribute": Actor -> Attribute -> Explainer. Use it when the claim gives the actor a characteristic, quality or condition. Example: actor "росія", attribute "занепадаюча держава", explainer "через тиск санкцій на економіку"; narrative "Росія є занепадаючою державою, бо санкції послаблюють її економіку."
   The explainer may give the cause, the means, the purpose or the consequence, but only if the memes show it; otherwise leave it empty. It must add new information, not repeat the action or attribute.

Rules:
- Keep the meaning of the memes. Do not add intentions, causes or blame that the memes do not show. If the memes are ambiguous, keep the narrative general rather than invent details.
- The narrative sentence contains a cause ("бо", "тому що", "через", "оскільки") only when the explainer is filled. With an empty explainer it is just actor + action + target actor, or actor + attribute. Example: "Росія руйнує Україну." / "Путін є слабким лідером."
- Narratives are about the actors, not about the pictures. Do not describe what a meme shows or how someone looks ("зображений", "виглядає", "на мемі", "у костюмі"). If the memes mock someone's appearance, write what the mockery says about that person (for example that he is old and weak), or write fewer claims.
- Use the names of recognized public figures, the surname only (Путін, not Володимир Путін). Do not identify other people by their faces.
- Write all values in <<LANGUAGE>>; "type" stays in English.
- The examples above only show the format. Do not reuse them unless the memes are really about that.

Return ONLY one JSON object:
{"shared_content": "one sentence: what these memes have in common",
 "claims": [{"claim": "...", "type": "action" or "attribute", "actor": "...", "action": "... (type action only, else empty)", "target_actor": "... (type action only, else empty)", "attribute": "... (type attribute only, else empty)", "explainer": "... or empty", "narrative": "the full narrative sentence"}],
 "supporting_memes": [the numbers of the memes (1 to <<N>>) that support the first narrative; check every meme]}
"""


# ---------- prepare ----------

def is_vague(opinion):
    # Imported here: compare_vlm_runs pulls in sentence-transformers, which the Kaggle run step does not need.
    from compare_vlm_runs import is_vague as vague
    return vague(opinion)


def load_clusters(approach):
    """Long table: cluster_id, meme_id, plus a {cluster_id: label text} dict (empty for non-MemeTT)."""
    folder = OUTPUTS / approach
    assignments = folder / "viewpoint_assignments.csv"
    if assignments.exists():
        viewpoints = pd.read_csv(assignments)
        leaves = pd.read_csv(folder / "leaves.csv")
        narrative = leaves.loc[~leaves["is_residual"], "cluster_id"]
        viewpoints = viewpoints[viewpoints["cluster_id"].isin(narrative)]
        labels = {}
        for cluster_id, group in viewpoints.groupby("cluster_id"):
            leaf = leaves.set_index("cluster_id").loc[cluster_id]
            # Opinions that only repeat the sentiment ("негативна", negative) tell the VLM nothing.
            opinions = group.loc[~group["opinion"].map(is_vague), "opinion"].value_counts().head(5).index
            labels[cluster_id] = (f"Cluster label (target / aspect / sentiment): {leaf['label']}\n"
                                  f"Most common opinions in the cluster: {'; '.join(opinions)}\n")
        members = viewpoints[["cluster_id", "meme_id"]].drop_duplicates()
        return members, labels
    clusters = pd.read_csv(folder / "clusters.csv", usecols=["meme_id", "cluster_id"])
    return clusters[clusters["cluster_id"] >= 0], {}


def key_message_space():
    if not KEY_MESSAGE_EMBEDDINGS.exists():
        # .npy files are not in git: on a fresh clone, build the space as compare_approaches.py does.
        from compare_approaches import load_key_message_space
        load_key_message_space()
    ids = pd.read_csv(KEY_MESSAGE_IDS)["meme_id"]
    embeddings = np.load(KEY_MESSAGE_EMBEDDINGS)
    return dict(zip(ids, range(len(ids)))), embeddings


def representatives(meme_ids, index, embeddings, k):
    """k-1 memes closest to the centroid + 1 by MMR. Memes without a key message are used last."""
    known = [m for m in meme_ids if m in index]
    if len(known) <= k:
        return (known + [m for m in meme_ids if m not in index])[:k]
    vectors = embeddings[[index[m] for m in known]]
    centroid = vectors.mean(axis=0)
    centroid /= np.linalg.norm(centroid)
    closeness = vectors @ centroid
    order = list(np.argsort(-closeness))
    chosen = order[:k - 1]
    rest = [i for i in order if i not in chosen]
    redundancy = (vectors[rest] @ vectors[chosen].T).max(axis=1)
    mmr = MMR_LAMBDA * closeness[rest] - (1 - MMR_LAMBDA) * redundancy
    chosen.append(rest[int(np.argmax(mmr))])
    return [known[i] for i in chosen]


def figures_by_meme(min_score):
    if not FACES_PATH.exists():
        return {}
    faces = pd.read_csv(FACES_PATH)
    faces = faces[faces["name"].notna() & (faces["name"] != "") & (faces["best_score"] >= min_score)]
    faces = faces.sort_values(["meme_id", "face_area"], ascending=[True, False])
    return faces.groupby("meme_id")["name"].agg(lambda s: "; ".join(dict.fromkeys(s))).to_dict()


def prepare(args):
    members, labels = load_clusters(args.approach)
    sizes = members.groupby("cluster_id")["meme_id"].nunique()
    cluster_ids = sizes.index
    if args.sample:
        eligible = sizes[sizes >= args.min_memes].index.to_series()
        cluster_ids = eligible.sample(min(args.sample, len(eligible)), random_state=RANDOM_STATE).sort_values()
    metadata = pd.read_csv(METADATA_PATH).set_index("meme_id")
    index, embeddings = key_message_space()
    figures = figures_by_meme(FACE_MIN_SCORE)

    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    path = JOBS_DIR / f"jobs_{args.approach}{'_sample' if args.sample else ''}.jsonl"
    with path.open("w", encoding="utf-8") as file:
        for cluster_id in cluster_ids:
            meme_ids = members.loc[members["cluster_id"] == cluster_id, "meme_id"].unique().tolist()
            chosen = representatives(meme_ids, index, embeddings, args.k)
            job = {
                "approach": args.approach, "cluster_id": int(cluster_id), "n_memes": len(meme_ids),
                "label": labels.get(cluster_id, ""),
                "memes": [{"meme_id": m, "image_path": metadata.loc[m, "image_path"],
                           "ocr": " ".join(str(metadata.loc[m, "ocr_raw"]).split())[:MAX_OCR_CHARS]
                           if pd.notna(metadata.loc[m, "ocr_raw"]) else "",
                           "figures": figures.get(m, "")} for m in chosen],
            }
            file.write(json.dumps(job, ensure_ascii=False) + "\n")
    print(f"{args.approach}: {len(cluster_ids)} clusters -> {path}")


# ---------- run ----------

def build_prompt(job):
    blocks = []
    for i, meme in enumerate(job["memes"], start=1):
        blocks.append(f"Meme {i}:\n  OCR text: {meme['ocr'] or '(no text detected)'}\n"
                      f"  Recognized public figures: {meme['figures'] or '(none)'}")
    return (PROMPT.replace("<<N>>", str(len(job["memes"])))
            .replace("<<MEMES>>", "\n".join(blocks))
            .replace("<<LABEL>>", job["label"])
            .replace("<<LANGUAGE>>", OUTPUT_LANGUAGE))


def encode_image(path, max_side):
    with Image.open(path) as image:
        image = image.convert("RGB")
        image.thumbnail((max_side, max_side))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode()


def parse(text, n_memes):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        try:
            data = json.loads(match.group(0)) if match else None
        except json.JSONDecodeError:
            data = None
    if not isinstance(data, dict) or not isinstance(data.get("claims"), list) or not data["claims"]:
        return None, "no claims"
    claims = []
    for claim in data["claims"][:3]:
        if not isinstance(claim, dict):
            return None, "a claim is not an object"
        item = {key: str(claim.get(key) or "").strip() for key in
                ("claim", "type", "actor", "action", "target_actor", "attribute", "explainer", "narrative")}
        item["type"] = item["type"].lower()
        if item["type"] not in TYPES:
            return None, f"invalid type: {item['type']!r}"
        missing = [key for key in ("claim", "actor", "narrative") if not item[key]]
        missing += ["action"] if item["type"] == "action" and not item["action"] else []
        missing += ["attribute"] if item["type"] == "attribute" and not item["attribute"] else []
        if missing:
            return None, f"claim is missing {missing}"
        claims.append(item)
    # support: how many of the shown memes back the first narrative ("all", "most", "some").
    numbers = data.get("supporting_memes")
    numbers = {n for n in numbers if isinstance(n, int) and 1 <= n <= n_memes} if isinstance(numbers, list) else set()
    support = ("all" if len(numbers) == n_memes else "most" if len(numbers) > n_memes / 2 else "some") if numbers else ""
    return {"shared_content": str(data.get("shared_content") or "").strip(), "claims": claims,
            "supporting_memes": sorted(numbers), "support": support}, None


def run_job(job, model, max_side, timeout):
    start = time.time()
    record = {"approach": job["approach"], "cluster_id": job["cluster_id"], "model": model, "ok": False,
              "memes": [m["meme_id"] for m in job["memes"]], "attempts": 0, "seconds": None,
              "parsed": None, "error": None, "raw_response": None}
    try:
        images = [encode_image(PROJECT_ROOT / m["image_path"], max_side) for m in job["memes"]]
    except Exception as error:
        record["error"] = f"cannot read image: {error}"
        return record
    payload = {"model": model, "stream": False, "format": "json", "options": {"temperature": 0},
               "messages": [{"role": "user", "content": build_prompt(job), "images": images}]}
    for attempt in range(1, MAX_ATTEMPTS + 1):
        record["attempts"] = attempt
        try:
            response = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
            response.raise_for_status()
            raw = response.json()["message"]["content"]
        except requests.exceptions.ConnectionError:
            raise SystemExit(f"Cannot connect to Ollama at {OLLAMA_URL}; is it running and is {model} pulled?")
        except Exception as error:
            record["error"] = f"request failed: {error}"
            break
        record["raw_response"] = raw
        parsed, error = parse(raw, len(job["memes"]))
        if error is None:
            record.update(ok=True, parsed=parsed, error=None)
            break
        record["error"] = error
    record["seconds"] = round(time.time() - start, 2)
    return record


def results_path(jobs_path, model, version=PROMPT_VERSION):
    stem = Path(jobs_path).stem.removeprefix("jobs_")
    suffix = f"_{version}" if version else ""
    return RESULTS_DIR / f"{stem}_{re.sub(r'[^A-Za-z0-9._-]+', '_', model)}{suffix}.jsonl"


def run(args):
    jobs = [json.loads(line) for line in open(args.jobs, encoding="utf-8") if line.strip()]
    path = results_path(args.jobs, args.model)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = []
    if path.exists():
        done = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        done = [r for r in done if r["ok"]]          # failed clusters are retried
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done), encoding="utf-8")
    done_ids = {r["cluster_id"] for r in done}
    print(f"{len(jobs)} clusters, {len(done_ids)} already done -> {path}")
    new = 0
    with path.open("a", encoding="utf-8") as file:
        for job in tqdm(jobs, desc=f"Narratives with {args.model}"):
            if job["cluster_id"] in done_ids:
                continue
            if args.limit and new >= args.limit:
                break
            new += 1
            record = run_job(job, args.model, args.max_side, args.timeout)
            tqdm.write(f"cluster {record['cluster_id']}: ok={record['ok']}, {record['seconds']} s {record['error'] or ''}")
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()
    records = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    ok = [r for r in records if r["ok"]]
    seconds = pd.Series([r["seconds"] for r in records if r.get("seconds")])
    print(f"Done: {len(ok)}/{len(jobs)} clusters with a valid narrative"
          + (f", median {seconds.median():.0f} s per cluster" if len(seconds) else ""))


# ---------- baseline ----------

def baseline(args):
    """The key message of the most typical meme of every cluster, in the format of the VLM results."""
    messages = {}
    for line in open(args.semantic, encoding="utf-8"):
        record = json.loads(line)
        if record["ok"] and record["parsed"].get("key_message"):
            messages[record["meme_id"]] = record["parsed"]["key_message"].strip()
    jobs = [json.loads(line) for line in open(args.jobs, encoding="utf-8") if line.strip()]
    path = results_path(args.jobs, BASELINE_NAME, version="")
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = 0
    with path.open("w", encoding="utf-8") as file:
        for job in jobs:
            # Representatives are ordered by closeness to the centroid; the first one with a key message wins.
            meme_id = next((m["meme_id"] for m in job["memes"] if m["meme_id"] in messages), None)
            record = {"approach": job["approach"], "cluster_id": job["cluster_id"], "model": BASELINE_NAME,
                      "ok": meme_id is not None, "memes": [m["meme_id"] for m in job["memes"]],
                      "attempts": 0, "seconds": 0, "parsed": None,
                      "error": None if meme_id else "no key message for the representative memes",
                      "raw_response": None, "source_meme": meme_id}
            if meme_id:
                text = messages[meme_id]
                # Not one of the two formulas: the type and its parts stay empty.
                claim = {"claim": text, "type": "", "actor": "", "action": "", "target_actor": "",
                         "attribute": "", "explainer": "", "narrative": text}
                record["parsed"] = {"shared_content": text, "claims": [claim], "support": ""}
                ok += 1
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Baseline: {ok}/{len(jobs)} clusters with a key message -> {path}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="step", required=True)
    p = sub.add_parser("prepare", help="pick representative memes and write a jobs file (CPU)")
    p.add_argument("--approach", required=True, help="folder in outputs/, e.g. memett_ukr_faces or image_only_ukr")
    p.add_argument("--k", type=int, default=N_REPRESENTATIVES, help="representative memes per cluster")
    p.add_argument("--sample", type=int, default=0, help="only this many random clusters (for evaluation)")
    p.add_argument("--min-memes", type=int, default=MIN_CLUSTER_MEMES, help="with --sample: minimum cluster size")
    r = sub.add_parser("run", help="generate narratives with a VLM through Ollama (GPU)")
    r.add_argument("--jobs", required=True)
    r.add_argument("--model", default="qwen2.5vl:7b")
    r.add_argument("--max-side", type=int, default=MAX_IMAGE_SIDE)
    r.add_argument("--timeout", type=int, default=REQUEST_TIMEOUT)
    r.add_argument("--limit", type=int, default=0, help="stop after this many new clusters (a quick trial)")
    b = sub.add_parser("baseline", help="narrative = key message of the most typical meme (CPU, no model)")
    b.add_argument("--jobs", required=True)
    b.add_argument("--semantic", default=SEMANTIC_PATH, help="VLM extraction .jsonl with the key messages")
    args = parser.parse_args()
    {"prepare": prepare, "run": run, "baseline": baseline}[args.step](args)


if __name__ == "__main__":
    main()
