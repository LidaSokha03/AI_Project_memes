# Meme Narratives: repeated narratives in Ukrainian Telegram memes

Semester project for the "Artificial Intelligence" course, Ukrainian Catholic University, Faculty of Applied Sciences, 2026.
Authors: **Anna Kryvulia** ([@anna-kryvulia](https://github.com/anna-kryvulia)), **Lidiia Sokha** ([@LidaSokha03](https://github.com/LidaSokha03)).

## Problem

Memes from Ukrainian Telegram channels often repeat the same message across different templates and pictures. We want to find such repeated narratives automatically and compare which approaches (image only, text only, multimodal, VLM + hierarchical clustering) give the most relevant and distinct narratives.

- **Input:** a set of meme images.
- **Output:** clusters of memes, each with a narrative of one of two types: an action narrative, *Actor → Action → Target → Explainer*, when the memes show someone doing something to someone, or an attribute narrative, *Actor → Attribute → Explainer*, when the memes describe a quality of one actor with no second party.

Why it is hard:
- the main message is often in the text inside the image (Ukrainian, Russian, English);
- the targets are real people (Putin, Zelensky, Trump) who have to be recognized;
- sarcasm: the literal reading is often the opposite of the message.

## Data

| What | Size |
|---|---|
| Raw images (`data/raw/ukr`, `data/raw/rus`) | 9,788 Ukrainian + 6,507 Russian memes |
| Working subset (`data/splits/working_subset_4000_ids.csv`, seed 42) | 4,000 memes: 2,390 Ukrainian, 1,610 Russian |
| Main experiment | **2,390 Ukrainian memes** (2,213 of them have usable OCR text) |
| VLM benchmark (`data/splits/benchmark_ukr60_ids.csv`) | 60 memes: 30 with a recognized face, 30 without |
| Comparison with the original MemeTT method, which our approach builds on (`data/splits/memett_original_sample300_ids.csv`) | 300 memes |
| OCR evaluation (`data/eval/ocr_eval_gold.csv`) | 60 memes with a hand transcription |
| Face gallery (`data/reference/public_figures.csv`) | 76 public figures, photos from Wikimedia Commons |

Sources: the SUCHO and Toxic Memes meme collections (Telegram channels). Raw images are not committed (`data/raw/*` is in `.gitignore`); the repository holds only metadata, OCR, VLM and clustering results.

## Approach

```
meme ──► 1. Read the meme: OCR (PaddleOCR) + face recognition of 76 public figures (InsightFace)
     ──► 2. Baselines: clustering by text only, image only, and image + text
     ──► 3. Viewpoints: Qwen3-VL-30B (prompt v3, in Ukrainian) → target / aspect / opinion / sentiment
     ──► 4. MemeTT clustering: first by target, then by aspect
     ──► 5. A narrative per cluster: the VLM looks at 3–4 memes → Actor → Action → Target → Explainer
```

Our approach builds on the MemeTT method: a VLM extracts viewpoints from each meme, and the viewpoints are clustered hierarchically.

Example viewpoint: target *Trump*, aspect *promise to end the war within a day*, opinion *implausible and impossible to keep*, sentiment *negative*.

Our contribution on top of existing components: adapting MemeTT to Ukrainian memes (a VLM prompt with OCR text and names from faces, target canonicalization, war-side split, generic-target filter), the face gallery, narrative generation following the claims → narratives methodology, and the human evaluation protocol. Existing components: PaddleOCR, InsightFace buffalo_l, Qwen-VL through Ollama, CLIP, SigLIP 2, multilingual-e5, UMAP, HDBSCAN, BERTopic.

### Baselines

All on the same 2,390 memes, UMAP + HDBSCAN (seed 42):

| Approach | Model | Script |
|---|---|---|
| Image only | CLIP ViT-B/32 | `src/baselines/image_only.py` |
| OCR text only | multilingual-e5-base | `src/baselines/text_only.py` |
| Image + text | CLIP | `src/baselines/multimodal.py` |
| Image + text (multilingual) | SigLIP 2 | `src/baselines/multimodal_mling.py` |
| Key message + image | SigLIP 2 + e5 | `src/baselines/hybrid.py` |
| TM-FID (original and adapted) | BERTopic | `src/tmfid.py` |
| MemeTT as in the paper | English, image only | `src/memett_original.py` |

## Results

### Clustering, all 2,390 Ukrainian memes

| Approach | Clusters | % memes clustered | Median size |
|---|---|---|---|
| Image only (CLIP) | 38 | 65% | 34.5 |
| OCR text only (e5)\* | 34 | 69% | 35.5 |
| Image + text (CLIP) | 43 | 68% | 35 |
| Image + text (SigLIP 2) | 37 | 60% | 39 |
| Key message + image (hybrid) | 38 | 65% | 33.5 |
| TM-FID, original\* | 6 | 99% | 232.5 |
| TM-FID, adapted\* | 35 | 74% | 43 |
| **MemeTT, ours** | **248** narrative | **49%** (68% in any cluster) | **4** |

\* of the 2,213 memes with text. Source: `outputs/*_ukr/metrics.csv`, `outputs/memett_ukr_v3/metrics.csv`.

High coverage alone does not mean good narratives: the baselines group memes by template, drawing style or language.

### Same 300 memes: MemeTT from the paper vs ours

| Variant | Narrative coverage | Clusters mixing war sides |
|---|---|---|
| MemeTT as in the paper (English, image only) | 11% | 1 |
| + our prompt (OCR, faces, Ukrainian) | 30% | 3 |
| + normalization (full pipeline) | 29% | 0 |

Source: `outputs/memett_original_sample300/summary.md`.

### Ablation of the adaptations (2,390 memes)

The extraction matters most: moving from Qwen2.5-VL-7B / prompt v2 to Qwen3-VL-30B / prompt v3 doubles narrative coverage (27% → 49%). Normalization barely changes coverage but makes the clusters correct: without the war-side split, mixed-side clusters go from 3 to 21; without canonicalization, Trump splits into two topics. Table: `outputs/ablation/summary.md`, findings: `outputs/ablation/findings.md`.

### Choosing the VLM (benchmark, 20 memes)

| Run | Seconds per meme | Generic targets | Named-figure recall |
|---|---|---|---|
| Qwen2.5-VL-7B, prompt v2 | 9.2 | 17.9% | 7.1% |
| Qwen2.5-VL-7B, prompt v3 | 8.8 | 11.1% | 21.4% |
| **Qwen3-VL-30B, prompt v3** | **6.4** | **3.4%** | **85.7%** |

Source: `experiments/vlm_benchmark/benchmark_summary.csv`.

### Human evaluation of the narratives

Two annotators rated whether a narrative fits the memes of its cluster (yes = 1, partly = 0.5, no = 0). Our narratives fit their memes best: **relevance 0.52** vs 0.28–0.48 for the other approaches, inter-annotator agreement **κ = 0.59**. Script: `src/human_eval.py`.

### OCR

PaddleOCR on 60 Ukrainian memes: CER 0.258, WER 0.40 (median CER 0.145). On low-confidence memes CER reaches 0.51. Source: `outputs/ocr_eval/summary.csv`.

### What did not work

- **Sarcasm and irony** are read literally (a meme where the Nova Poshta logo says "we'll deliver" became the narrative "Ukraine has no modern weapons").
- **Grouping by name only**: several Zelensky clusters are held together by the name, not by the message.
- The baselines group by template, style or language, not by meaning.

Details: `outputs/eval/error_analysis.md`.

## How to run

### Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Also needed: `insightface` and `onnxruntime` (faces), `bertopic` (TM-FID), [Ollama](https://ollama.com) ≥ 0.12.7 with the `qwen3-vl:30b-a3b-instruct` model (extraction and narratives; needs a GPU with ≈ 20 GB, we used the free 2× T4 on Kaggle).

Put the raw images into `data/raw/ukr/` and `data/raw/rus/`. All scripts run from the repository root.

### Reproduce the key numbers (no GPU)

The VLM results are already in the repository, so clustering and tables can be reproduced on a CPU:

```bash
python src/memett_clustering.py --dataset ukr --viewpoints data/processed/07_viewpoints_faces_v3.csv --tag v3   # MemeTT, 248 clusters / 49%
python src/ablation.py --table-only        # ablation table
python src/compare_approaches.py --dataset ukr
python src/cluster_viewer.py --approach memett_ukr_v3   # HTML page with the clusters
```

### Full pipeline

| Step | Command / notebook | Output |
|---|---|---|
| 1. Metadata and subset | `notebooks/01_data_preparation.ipynb`, `src/prepare_dataset.py`, `src/create_subset.py` | `data/processed/01_*.csv`, `02_*.csv` |
| 2. OCR | `notebooks/02_ocr.ipynb`, `src/ocr.py` | `data/processed/03_metadata_ocr.csv` |
| 3. Face gallery and recognition | `src/build_face_gallery.py`, `src/recognize_faces.py --dataset ukr` | `data/processed/06_faces*.csv` |
| 4. VLM extraction (GPU) | `notebooks/04_vlm_extraction_kaggle.ipynb` or `src/semantic_pilot.py --model qwen3-vl:30b-a3b-instruct --prompt v3 --dataset ukr --n 0` | `data/processed/04_semantic_v3_ukr.jsonl` |
| 5. Normalization | `src/semantic_report.py`, `src/semantic_canonicalize.py`, `src/apply_face_names.py` | `data/processed/05_*_v3.csv`, `07_*_v3.csv` |
| 6. MemeTT clustering | `src/memett_clustering.py --dataset ukr ...` | `outputs/memett_ukr_v3/` |
| 7. Narratives (GPU) | `src/generate_narratives.py prepare/run`, `notebooks/05_narratives_kaggle.ipynb` | `outputs/narratives/` |
| 8. Baselines | `src/baselines/*.py`, `src/tmfid.py`, `src/memett_original.py` | `outputs/<approach>_ukr/` |
| 9. Evaluation | `src/ocr_eval.py`, `src/compare_vlm_runs.py`, `src/ablation.py`, `src/human_eval.py build/score` | `outputs/ocr_eval/`, `outputs/ablation/`, `outputs/eval/` |

The random seed is 42 everywhere. VLM generation can differ slightly between runs.

## Repository structure

```
data/
  raw/           raw images (not in git)
  processed/     metadata, OCR, VLM viewpoints, faces
  reference/     list of public figures and the face gallery index
  splits/        fixed samples (4000, benchmark 60, 300 for MemeTT)
  narratives/    narrative generation jobs
  eval/          annotation forms and results, OCR gold standard
experiments/     VLM pilots, model benchmark, prompts v1–v3
notebooks/       notebooks for data, OCR and GPU runs (Colab / Kaggle)
outputs/         clusters, metrics, narratives, ablation, error analysis
src/             all pipeline code; src/baselines/ holds the baselines
```

## Ethics and limitations

- The memes contain faces of real people. We recognize only 76 public figures from Wikimedia Commons photos; all other faces stay unknown. InsightFace buffalo_l models are licensed for non-commercial research only.
- Raw images and personal data from Telegram (authors, captions) are not published in the repository.

## AI usage

- **ChatGPT**: structure and wording of the project proposal text, finding additional papers in related areas.
- **Claude (Claude Code)**: help with code (pipeline scripts, refactoring), translating comments and documentation.
- **Qwen2.5-VL / Qwen3-VL** are part of the method (viewpoint extraction and narrative generation), not a helper tool.
- **How we checked:** VLM output was reviewed by hand on HTML pages (`src/semantic_review.py`, `src/cluster_viewer.py`), models were compared on a hand-marked benchmark, narratives were rated by two annotators, and errors were analysed by hand (`outputs/eval/error_analysis.md`).

## Contribution statement

- **Lidiia Sokha (50%)**: data preparation and splits, OCR and OCR quality evaluation (CER/WER), baselines (image-only, text-only, SigLIP 2 multimodal, hybrid), TM-FID original and adapted, narrative jobs for the other approaches, annotation.
- **Anna Kryvulia (50%)**: VLM extraction (pilots, prompts v1–v3, benchmark, Kaggle runs), face recognition, canonicalization, MemeTT clustering, narrative generation, ablation, the original MemeTT baseline, human evaluation protocol, error analysis, annotation.

Both members agree with this split.

## References

- MemeTT: hierarchical clustering of meme viewpoints (target → aspect).
- TM-FID: BERTopic-based topic modelling for memes.
- Models: Qwen3-VL, Qwen2.5-VL, CLIP, SigLIP 2, multilingual-e5, InsightFace, PaddleOCR.
- Data: the SUCHO and Toxic Memes collections; public figure photos from Wikimedia Commons.
