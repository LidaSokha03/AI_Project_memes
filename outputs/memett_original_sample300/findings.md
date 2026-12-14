# Unadapted MemeTT vs our pipeline: findings (task 9)

Run: Kaggle 2×T4, qwen3-vl:30b-a3b-instruct, prompt `memett` (MemeTT-style reconstruction:
English, image only, no OCR text, no faces), 300 memes from
data/splits/memett_original_sample300_ids.csv. 300/300 valid JSON, no retries, 0.22 GPU-h
(median 2.6 s per meme). The prompt is a reconstruction, since the paper's prompt was not
accessible, so the report should call this row "MemeTT-style".

All three rows use the same model, the same 300 memes and the same MemeTT clustering code and
settings (summary.md, comparison.csv).

| row | narrative coverage | any cluster | narrative clusters | named-figure clusters | mixed-side | silhouette |
|---|---|---|---|---|---|---|
| original (MemeTT-style) | 11% | 36% | 11 | 5 | 1 | −0.074 |
| v3_unadapted (our prompt only) | 30% | 47% | 23 | 8 | 3 | −0.051 |
| adapted (full pipeline) | 29% | 48% | 21 | 9 | 0 | −0.049 |

Coverage is lower than on the full run (49% / 68%) for every row, because the MemeTT size
thresholds are fixed and 300 memes give fewer repeats. Compare the rows with each other, not
with the full run.

## 1. Most of the gain comes from the prompt

Our prompt v3 almost triples narrative coverage (11% → 30%) and doubles the number of
narrative clusters (11 → 23) on the same memes and the same model. The rest of the pipeline
(canonicalization, faces, generic filter) adds little on coverage at this size (30% → 29%,
47% → 48%). Its job is quality: it removes the 3 clusters that mix the two sides of the war
and adds one named-figure cluster. The ablation (outputs/ablation/findings.md) shows the
same on the full 2,390 memes.

## 2. Why the MemeTT-style extraction clusters poorly

- **No text, so no message.** Without the caption, the model describes what it sees.
  16 memes (5%) get no viewpoint at all (v3: 0). 24 of 363 viewpoints have a generic target
  ("man", "a person", "woman", "cat", "dog"). Frequent aspects are about the picture:
  "behavior" 15, "appearance" 10, "facial expression" 10. Two of the 11 narrative clusters
  are "putin / facial expression" and "putin / appearance", which are not narratives.
- **Aspects do not repeat.** 238 distinct aspects for 363 viewpoints, mostly one-off English
  phrases. MemeTT clusters by target and then by aspect, so most memes end up in residual
  "/ other" clusters: 11 of the 22 clusters are residual, and they hold more than twice as
  many memes as the narrative ones.
- **The same figure is split.** Without canonicalization, Putin is split into two topics,
  "putin" and "vladimir putin" (residual clusters of 15 and 11 memes), and Trump into
  "trump" and "donald trump". Both splits
  are in residual clusters, so the `figure_topic_splits` check (narrative clusters only)
  shows 0. Our pipeline has none.
- **No faces.** The baseline can only name people it recognizes from the picture. The
  largest topic of our pipeline on the sample, "російський військовий" (Russian soldier, from faces and
  role words), has no counterpart in the baseline. Those memes go to "russia", "russian
  military" or a generic "man".
## 3. What it means for the report

- Baseline (1) of the proposal is done, on a 300-meme sample. A full run would take about
  1.7 GPU-h at the measured speed. It is not needed for the conclusion.
- Main claim: adapting the extraction to Ukrainian memes (reading the caption, Ukrainian
  output, names from faces) is the change that matters. Canonicalization and side-splitting
  fix the remaining errors (mixed-side clusters, split figures) without changing coverage.
- Limits: one sample of 300, one seed, a reconstructed prompt, and no human rating yet.
  Cluster quality has to be confirmed in task 6.
