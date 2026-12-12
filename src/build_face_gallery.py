"""
Build a reference face gallery for public figures from Wikimedia Commons.

For every person in data/reference/public_figures.csv:
  1. English Wikipedia gives the Wikidata id and the lead photo of the article;
  2. Wikidata gives the main image(s) (P18), the Commons category (P373) and the
     person's articles in other Wikipedias;
  3. candidate photos = the lead photos of those other-language articles + Commons photos
     tagged "depicts: <person>" + a Commons name search + the Commons category (at most
     --max-candidates in total), downloaded as 330 px thumbnails. Wikimedia throttles thumbnails it has to render (one run got
     "retry after 600 s"), so popular photos and a small size keep the build fast, and a
     throttled photo is skipped instead of waited for;
  4. the anchor is the face in the lead photo / P18 images. A candidate photo is kept if
     one of its faces is similar to the anchor (ArcFace cosine >= --anchor-sim), then the
     kept faces are re-checked against their own centroid (>= --centroid-sim), so group
     photos and photos of other people from the category are dropped;
  5. at most --max-faces faces per person are kept.

Outputs:
  - data/reference/gallery_index.csv: one row per kept face with the source file, URL,
    license and author (for attribution), and its similarities;
  - data/reference/gallery_embeddings.npy: embeddings in the same row order (not in git);
  - data/reference/gallery/<person>/: downloaded thumbnails and the person's kept faces
    (faces.pkl); not in git, reused between runs, so a rerun only builds missing people.

Usage (from the project root):
    python src/build_face_gallery.py
    python src/build_face_gallery.py --only "Vladimir Putin,Viktor Orban"   # rebuild some people
    python src/build_face_gallery.py --rebuild                              # rebuild everyone
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import hashlib
import re
import time

import numpy as np
import pandas as pd
import requests
from tqdm.auto import tqdm

from face_utils import detect_faces, load_face_model


PROJECT_ROOT = Path.cwd()
REFERENCE_DIR = PROJECT_ROOT / "data" / "reference"
FIGURES_PATH = REFERENCE_DIR / "public_figures.csv"
GALLERY_DIR = REFERENCE_DIR / "gallery"
INDEX_PATH = REFERENCE_DIR / "gallery_index.csv"
EMBEDDINGS_PATH = REFERENCE_DIR / "gallery_embeddings.npy"

WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "meme-research-gallery-builder/0.2 (academic course project; non-commercial)"}
# One session = reused connections; opening a new HTTPS connection per request was the
# main cost (about 2 minutes per person).
SESSION = requests.Session()
SESSION.headers.update(HEADERS)
# Standard Wikimedia thumbnail width; 330 px is what infoboxes use, so it is often cached.
THUMB_WIDTH = 330
# Wikipedias whose lead photos are used as extra candidates.
LANGUAGES = ["uk", "ru", "de", "fr", "pl"]
DOWNLOAD_DELAY = 0.5
# Wikimedia API etiquette: one request at a time with a pause; parallel requests got the
# whole network throttled (HTTP 429 on every API).
API_DELAY = 1.0

MAX_CANDIDATES = 25
MAX_FACES = 12
ANCHOR_SIM = 0.45
CENTROID_SIM = 0.50


def api_get(url, params, retries=6):
    """API call that survives throttling (429) and short network drops (Wi-Fi, DNS)."""
    for attempt in range(retries):
        time.sleep(API_DELAY)
        try:
            response = SESSION.get(url, params={**params, "format": "json"}, timeout=60)
        except requests.ConnectionError:
            if attempt == retries - 1:
                raise
            time.sleep(15 * (attempt + 1))
            continue
        if response.status_code == 429 and attempt < retries - 1:
            # Back off longer each time; retry-after alone (1-2 s) was too short to recover.
            time.sleep(max(int(response.headers.get("retry-after", 0)), 30 * (attempt + 1)))
            continue
        response.raise_for_status()
        return response.json()


def slug(text):
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()


def wikipedia_pages(titles):
    """title -> (wikidata id, lead image file name)."""
    result = {}
    for start in range(0, len(titles), 40):
        batch = titles[start:start + 40]
        data = api_get(WIKIPEDIA_API, {"action": "query", "titles": "|".join(batch), "redirects": 1,
                                       "prop": "pageprops|pageimages", "piprop": "name"})
        query = data["query"]
        # Map normalized / redirected titles back to the requested ones.
        back = {t: t for t in batch}
        for step in ("normalized", "redirects"):
            for item in query.get(step, []):
                back[item["to"]] = back.get(item["from"], item["from"])
        for page in query["pages"].values():
            requested = back.get(page["title"], page["title"])
            result[requested] = (page.get("pageprops", {}).get("wikibase_item"), page.get("pageimage"))
    return result


def wikidata_entity(qid):
    """(P18 images, Commons category, {language: article title})."""
    data = api_get(WIKIDATA_API, {"action": "wbgetentities", "ids": qid, "props": "claims|sitelinks"})
    entity = data["entities"][qid]
    claims = entity.get("claims", {})
    images = [c["mainsnak"]["datavalue"]["value"] for c in claims.get("P18", []) if "datavalue" in c["mainsnak"]]
    category = next((c["mainsnak"]["datavalue"]["value"] for c in claims.get("P373", []) if "datavalue" in c["mainsnak"]), None)
    sitelinks = {key.removesuffix("wiki"): value["title"] for key, value in entity.get("sitelinks", {}).items()}
    return images, category, sitelinks


def other_language_leads(sitelinks):
    """Lead photo file names of the person's articles in other Wikipedias."""
    files = []
    for language in LANGUAGES:
        if language not in sitelinks:
            continue
        try:
            data = api_get(f"https://{language}.wikipedia.org/w/api.php",
                           {"action": "query", "titles": sitelinks[language], "prop": "pageimages", "piprop": "name"})
        except requests.RequestException:
            continue
        for page in data["query"]["pages"].values():
            if page.get("pageimage"):
                files.append(f"File:{page['pageimage']}")
    return files


def commons_search(query, limit):
    data = api_get(COMMONS_API, {"action": "query", "list": "search", "srsearch": query,
                                 "srnamespace": 6, "srlimit": limit})
    return [m["title"] for m in data["query"]["search"]]


def commons_files(qid, name, category, limit):
    """Photos of the person on Commons, most reliable source first:
    files tagged "depicts: <person>" (structured data, P180), then a name search, then the
    Commons category (its first files are often maps, charts and posters, so it is last).
    Only JPEGs: PNGs are mostly diagrams and logos."""
    files = commons_search(f"haswbstatement:P180={qid} filetype:bitmap", limit)
    files += commons_search(f'"{name}" filetype:bitmap', limit)
    if category:
        data = api_get(COMMONS_API, {"action": "query", "list": "categorymembers", "cmtitle": f"Category:{category}",
                                     "cmtype": "file", "cmlimit": 50})
        files += [m["title"] for m in data["query"]["categorymembers"]]
    return [f for f in dict.fromkeys(files) if f.lower().endswith((".jpg", ".jpeg"))]


def strip_html(text):
    return re.sub(r"<[^>]+>", "", text or "").strip()


def file_info(titles):
    """file title -> dict(url, thumb, license, artist)."""
    info = {}
    for start in range(0, len(titles), 50):
        batch = titles[start:start + 50]
        data = api_get(COMMONS_API, {"action": "query", "titles": "|".join(batch), "prop": "imageinfo",
                                     "iiprop": "url|extmetadata", "iiurlwidth": THUMB_WIDTH})
        for page in data["query"]["pages"].values():
            if "imageinfo" not in page:
                continue
            item = page["imageinfo"][0]
            meta = item.get("extmetadata", {})
            info[page["title"]] = {
                "url": item.get("descriptionurl"),
                "thumb": item.get("thumburl") or item.get("url"),
                "license": strip_html(meta.get("LicenseShortName", {}).get("value")),
                "artist": strip_html(meta.get("Artist", {}).get("value"))[:200],
            }
    return info


def download(url, path):
    if path.exists() and path.stat().st_size > 0:
        return True
    for attempt in range(2):
        try:
            response = SESSION.get(url, timeout=(10, 30))
        except requests.RequestException:
            continue
        if response.status_code == 429:
            # Throttled: a short wait once, then skip this photo (long waits stall the build).
            wait = int(response.headers.get("retry-after", 10))
            if wait > 30:
                download.skipped += 1
                return False
            time.sleep(wait)
            continue
        if response.ok:
            path.write_bytes(response.content)
            time.sleep(DOWNLOAD_DELAY)
            return True
        return False
    return False


download.skipped = 0


def best_face(faces, reference=None):
    """The face most similar to reference, or the largest face if there is no reference."""
    if not faces:
        return None
    if reference is None:
        return max(faces, key=lambda f: (f[0][2] - f[0][0]) * (f[0][3] - f[0][1]))
    return max(faces, key=lambda f: float(f[2] @ reference))


def build_person(app, person, wiki, args):
    name = person["name_en"]
    qid, lead_image = wiki.get(person["wiki_title"], (None, None))
    if not qid:
        return [], f"{name}: Wikipedia page not found"
    p18, category, sitelinks = wikidata_entity(qid)
    anchor_files = [f"File:{f}" for f in dict.fromkeys(([lead_image] if lead_image else []) + p18)]
    leads = [f for f in dict.fromkeys(other_language_leads(sitelinks)) if f not in anchor_files]
    extra = [f for f in commons_files(qid, name, category, args.max_candidates) if f not in anchor_files and f not in leads]
    candidates = (leads + extra)[:args.max_candidates]
    info = file_info(anchor_files + candidates)

    folder = GALLERY_DIR / slug(name)
    folder.mkdir(parents=True, exist_ok=True)

    def faces_of(title):
        meta = info.get(title)
        if not meta or not meta["thumb"]:
            return None, []
        # Hash in the name: Cyrillic titles would otherwise all collapse to the same slug.
        digest = hashlib.md5(title.encode("utf-8")).hexdigest()[:10]
        path = folder / f"{slug(title.removeprefix('File:'))[:60]}_{digest}.jpg"
        if not download(meta["thumb"], path):
            return None, []
        try:
            return path, detect_faces(app, path, min_size=40, min_score=0.7)
        except Exception:
            return path, []

    # Anchor: largest face of each anchor image, averaged.
    anchor_vectors = []
    for title in anchor_files:
        _, faces = faces_of(title)
        face = best_face(faces)
        if face:
            anchor_vectors.append(face[2])
    if not anchor_vectors:
        return [], f"{name}: no face in the lead/P18 photo"
    anchor = np.mean(anchor_vectors, axis=0)
    anchor /= np.linalg.norm(anchor)

    rows = []
    for title in anchor_files + candidates:
        path, faces = faces_of(title)
        face = best_face(faces, anchor)
        if face is None:
            continue
        similarity = float(face[2] @ anchor)
        if similarity >= args.anchor_sim:
            rows.append({"name_uk": person["name_uk"], "name_en": name, "group": person["group"],
                         "file": title, "image_path": str(path.relative_to(PROJECT_ROOT)),
                         "bbox": face[0], "sim_to_anchor": round(similarity, 3),
                         "is_anchor": title in anchor_files, **{k: info[title][k] for k in ("url", "license", "artist")},
                         "embedding": face[2]})
    if not rows:
        return [], f"{name}: no matching faces"

    # Second pass: drop faces far from the centroid of the kept ones.
    centroid = np.mean([r["embedding"] for r in rows], axis=0)
    centroid /= np.linalg.norm(centroid)
    for row in rows:
        row["sim_to_centroid"] = round(float(row["embedding"] @ centroid), 3)
    rows = [r for r in rows if r["sim_to_centroid"] >= args.centroid_sim]
    rows = sorted(rows, key=lambda r: (-r["is_anchor"], -r["sim_to_centroid"]))[:args.max_faces]
    return rows, None


def result_path(name):
    return GALLERY_DIR / slug(name) / "faces.pkl"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-candidates", type=int, default=MAX_CANDIDATES)
    parser.add_argument("--max-faces", type=int, default=MAX_FACES)
    parser.add_argument("--anchor-sim", type=float, default=ANCHOR_SIM)
    parser.add_argument("--centroid-sim", type=float, default=CENTROID_SIM)
    parser.add_argument("--workers", type=int, default=1, help="people processed in parallel")
    parser.add_argument("--only", help="comma-separated name_en values to rebuild")
    parser.add_argument("--rebuild", action="store_true", help="rebuild everyone, ignoring saved results")
    args = parser.parse_args()

    figures = pd.read_csv(FIGURES_PATH)
    # Each finished person is saved to gallery/<person>/faces.pkl, so an interrupted build
    # (network drop, throttling) resumes where it stopped. Only people whose result is
    # missing, or that are named in --only, are (re)built.
    wanted = {n.strip() for n in args.only.split(",")} if args.only else set()
    if wanted:
        todo = figures[figures["name_en"].isin(wanted)]
    else:
        todo = figures[[args.rebuild or not result_path(name).exists() for name in figures["name_en"]]]
    print(f"To build: {len(todo)} of {len(figures)} people")

    problems = []
    if len(todo):
        app = load_face_model()
        wiki = wikipedia_pages(todo["wiki_title"].tolist())

        def run(person):
            try:
                rows, problem = build_person(app, person, wiki, args)
            except Exception as error:
                return f"{person['name_en']}: {error}"
            # Saved even when empty ("no face found"), but not after an error, so errors are retried.
            result_path(person["name_en"]).parent.mkdir(parents=True, exist_ok=True)
            pd.to_pickle(rows, result_path(person["name_en"]))
            return problem

        # One person at a time by default (--workers 1): Wikimedia throttles parallel clients.
        people = [person for _, person in todo.iterrows()]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            problems = [p for p in tqdm(pool.map(run, people), total=len(people), desc="People") if p]

    kept_rows, kept_embeddings = [], []
    for name in figures["name_en"]:
        if result_path(name).exists():
            for row in pd.read_pickle(result_path(name)):
                row = dict(row)
                kept_embeddings.append(row.pop("embedding"))
                kept_rows.append(row)

    index = pd.DataFrame(kept_rows)
    index.to_csv(INDEX_PATH, index=False)
    np.save(EMBEDDINGS_PATH, np.vstack(kept_embeddings).astype(np.float32))

    counts = index.groupby("name_en").size().reindex(figures["name_en"], fill_value=0)
    print(f"\nGallery: {len(index)} faces of {int((counts > 0).sum())}/{len(figures)} people")
    print(f"Faces per person: median {counts.median():.0f}, min {counts.min()}")
    print(f"Photos skipped because Wikimedia throttled them: {download.skipped}")
    few = counts[counts < 3]
    if len(few):
        print("Fewer than 3 faces: " + ", ".join(f"{n} ({c})" for n, c in few.items()))
    for problem in problems:
        print("Problem:", problem)
    print(f"Saved: {INDEX_PATH}, {EMBEDDINGS_PATH}")


if __name__ == "__main__":
    main()
