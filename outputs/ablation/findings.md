# MemeTT ablation (task 8): findings

Setup: 2,390 Ukrainian memes, Qwen3-VL-30B / prompt v3 extraction, the same MemeTT settings
for every variant (`src/ablation.py`). Each variant switches off one adaptation. The two
Qwen2.5-VL-7B / prompt v2 rows are the earlier runs and serve as the extraction ablation.
Full table: `ablation_table.csv` and `summary.md`.

| Variant | Narrative coverage | Any cluster | Narrative clusters | Named-figure clusters | Split figure topics | Mixed-side clusters | Generic-topic clusters | Silhouette |
|---|---|---|---|---|---|---|---|---|
| full | 49% | 68% | 248 | 122 | 0 | 3 | 0 | −0.046 |
| no role words | 49% | 68% | 248 | 123 | 0 | 2 | 0 | −0.044 |
| no face names | 48% | 67% | 247 | 122 | 0 | 2 | 0 | −0.044 |
| no war-side split | 48% | 67% | 244 | 123 | 0 | **21** | 0 | −0.044 |
| no embedding merge | 48% | 66% | 253 | 122 | 0 | 3 | 0 | −0.051 |
| no canonicalization | 47% | 64% | 247 | **110** | **3** | 3 | 0 | −0.054 |
| generic targets kept | 50% | 70% | 259 | 122 | 0 | 3 | **11** | −0.045 |
| none of them | 48% | 67% | 259 | 110 | 3 | 3 | 11 | −0.053 |
| 7B + v2, with faces | 27% | 44% | 174 | 67 | 2 | 3 | 0 | −0.098 |
| 7B + v2, no faces | 23% | 38% | 149 | 41 | 2 | 3 | 0 | −0.095 |

Checks: *split figure topics*: a public figure appears as a second topic under a longer
name ("дональд трамп" next to "трамп"); *mixed-side clusters*: a narrative cluster whose
raw targets mention Ukraine in some viewpoints and Russia in others; *generic-topic
clusters*: a narrative cluster about who is in the picture ("чоловік у костюмі", a man in a suit).

## What each adaptation does

1. **The extraction matters most.** Going from Qwen2.5-VL-7B / v2 to Qwen3-VL-30B / v3 doubles
   narrative coverage (27% → 49% with faces) and cuts the memes without a specific viewpoint from
   339 to 163. Named-figure clusters go from 67 to 122. Silhouette improves from −0.098 to −0.046.
   Nothing done after the extraction comes close to this.

2. **Face names now act inside the extraction.** On the 7B data, the face step replaced 175
   generic targets and raised coverage from 23% to 27% (named-figure clusters 41 → 67). On v3 it
   changes only 13 viewpoints (9 generic targets and 4 role words), so removing it changes almost
   nothing. The reason is that prompt v3 already gives the VLM the recognized names. Measuring
   faces on v3 directly would need another extraction run without the names (≈ 4 GPU-h), and
   the 7B rows already show the effect.

3. **Role words** ("президент", a president) affect 4 viewpoints, which is negligible on v3.

4. **Target canonicalization** adds only 2 points of coverage. Its real job is to keep one
   narrative in one cluster. Without it:
   - Trump splits into "трамп" (62 memes) and "дональд трамп" (11);
   - Russian soldiers split into "російські військові" (132), "російський військовий" (97) and
     "російська армія" (25);
   - named-figure clusters drop from 122 to 110, and silhouette drops from −0.046 to −0.054.

   Merging name variants alone is not enough: without the embedding merge (which unites plurals
   and synonyms) silhouette is −0.051.

5. **The war-side split** is a correctness fix, and coverage doesn't show it at all. Without the
   split, "українські військові" (Ukrainian soldiers, 44 memes) disappears into "російський
   військовий" (Russian soldier). 32 memes about the Ukrainian side end up under a Russian topic,
   and 21 narrative clusters mix the two sides (3 with the split).

6. **Skipping generic targets** lowers coverage slightly (70% → 68% any cluster). Keeping them
   gives 157 more memes a usable viewpoint and puts about 70 more memes into clusters, but it
   also adds 11 clusters about the picture
   ("чоловік у костюмі", 19 memes; "чоловік", 13), which are not narratives. So coverage can be
   inflated by clusters that are not narratives.

## For the report

- With all our CPU adaptations off, coverage is about the same (48% vs 49%). The adaptations
  don't make the clusters bigger. They make them **correct**: one figure is one topic, the war
  sides are not mixed, and there are no clusters about "a man in a suit".
- Coverage and silhouette alone can't judge clustering for narratives. We report the three
  checks above and rely on the human evaluation (task 6) for the rest.
- The large gain comes from the stronger VLM and prompt v3, which include the face names.
