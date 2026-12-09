"""
Pack everything the Colab or Kaggle VLM run needs into colab_bundle.zip.

The archive keeps the project layout, so after unzipping on Colab the scripts
run from the project root exactly as they do locally:
  - data/processed/03_metadata_ocr.csv (subset metadata + OCR text);
  - the images of that subset (data/raw/...);
  - src/*.py.

Usage (from the project root):
    python src/make_colab_bundle.py
Then either
  - Colab: upload colab_bundle.zip to Google Drive (memes_colab/) and follow
    notebooks/03_vlm_extraction_colab.ipynb;
  - Kaggle (2x T4, fits ~30B models): upload it as a Kaggle Dataset and follow
    notebooks/04_vlm_extraction_kaggle.ipynb.
"""

from pathlib import Path
import zipfile

import pandas as pd


PROJECT_ROOT = Path.cwd()
METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "03_metadata_ocr.csv"
OUTPUT_PATH = PROJECT_ROOT / "colab_bundle.zip"


def main():
    metadata = pd.read_csv(METADATA_PATH)
    files = [METADATA_PATH, *sorted((PROJECT_ROOT / "src").glob("*.py"))]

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
