"""
Pack everything the Colab or Kaggle VLM run needs into colab_bundle.zip.

The archive keeps the project layout, so after unzipping on Colab the scripts
run from the project root exactly as they do locally:
  - data/processed/03_metadata_ocr.csv (subset metadata + OCR text);
  - data/processed/06_faces.csv, data/reference/public_figures.csv (prompt v3 names);
  - data/processed/04_semantic.jsonl (current results, for comparison);
  - data/splits/*.csv (the benchmark ids);
  - data/narratives/jobs_*.jsonl (clusters and their representative memes for narratives);
  - the images of that subset (data/raw/...), or only one dataset's with --dataset;
  - src/*.py.

Usage (from the project root):
    python src/make_colab_bundle.py                 # all 4,000 memes
    python src/make_colab_bundle.py --dataset ukr   # Ukrainian memes only (smaller upload)
Then either
  - Colab: upload colab_bundle.zip to Google Drive (memes_colab/) and follow
    notebooks/03_vlm_extraction_colab.ipynb;
  - Kaggle (2x T4, fits ~30B models): upload it as a Kaggle Dataset and follow
    notebooks/04_vlm_extraction_kaggle.ipynb (extraction) or
    notebooks/05_narratives_kaggle.ipynb (narratives).
"""

from pathlib import Path
import argparse
import zipfile

import pandas as pd


PROJECT_ROOT = Path.cwd()
METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "03_metadata_ocr.csv"
OUTPUT_PATH = PROJECT_ROOT / "colab_bundle.zip"


EXTRA_FILES = [
    PROJECT_ROOT / "data" / "processed" / "06_faces.csv",
    PROJECT_ROOT / "data" / "processed" / "04_semantic.jsonl",
    PROJECT_ROOT / "data" / "reference" / "public_figures.csv",
    *sorted((PROJECT_ROOT / "data" / "splits").glob("*.csv")),
    *sorted((PROJECT_ROOT / "data" / "narratives").glob("jobs_*.jsonl")),   # generate_narratives.py prepare
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["all", "ukr", "rus"], default="all", help="pack only this dataset's images")
    args = parser.parse_args()

    metadata = pd.read_csv(METADATA_PATH)
    if args.dataset != "all":
        metadata = metadata[metadata["dataset"] == args.dataset]
    files = [METADATA_PATH, *[p for p in EXTRA_FILES if p.exists()], *sorted((PROJECT_ROOT / "src").glob("*.py"))]

    missing = 0
    for image_path in metadata["image_path"]:
        path = PROJECT_ROOT / image_path
        if path.is_file():
            files.append(path)
        else:
            missing += 1

    # Images are already compressed, so ZIP_STORED is much faster and barely bigger.
    with zipfile.ZipFile(OUTPUT_PATH, "w", compression=zipfile.ZIP_STORED) as archive:
        for path in files:
            archive.write(path, path.relative_to(PROJECT_ROOT))

    size_mb = OUTPUT_PATH.stat().st_size / 1024 / 1024
    print(f"Saved {OUTPUT_PATH} ({len(files)} files, {size_mb:.0f} MB)")
    if missing:
        print(f"Warning: {missing} images listed in the metadata were not found")


if __name__ == "__main__":
    main()
