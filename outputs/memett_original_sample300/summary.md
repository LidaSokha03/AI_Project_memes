# Unadapted MemeTT vs our pipeline, 300-meme sample (task 9)

| row | description | memes_with_viewpoint | viewpoints_per_meme | coverage_narrative_cluster | coverage_any_cluster | n_narrative_clusters | n_residual_clusters | n_topics | named_figure_clusters | figure_topic_splits | mixed_side_clusters | generic_topic_clusters | silhouette_original_cosine |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| original | MemeTT-style prompt (English, image only), raw targets, generic kept | 284 | 1.21 | 11% | 36% | 11 | 11 | 7 | 5 | 0 | 1 | 0 | -0.074 |
| v3_unadapted | our prompt v3 (Ukrainian, OCR, faces), raw targets, generic kept | 300 | 1.12 | 30% | 47% | 23 | 7 | 7 | 8 | 0 | 3 | 0 | -0.051 |
| adapted | our full pipeline (prompt v3 + canonicalization + faces + generic filter) | 300 | 1.12 | 29% | 48% | 21 | 8 | 7 | 9 | 0 | 0 | 0 | -0.049 |
