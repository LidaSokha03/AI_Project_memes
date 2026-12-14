# MemeTT ablation (task 8)

| variant | description | coverage (narrative) | coverage (any) | narrative clusters | residual | memes w/o specific viewpoint | topics | named-figure clusters | split figure topics | mixed-side clusters | generic-topic clusters | largest | median size | silhouette | intra sim | inter sim |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | all adaptations (= memett_ukr_v3) | 49% | 68% | 248 | 60 | 163 | 54 | 122 | 0 | 3 | 0 | 2% | 4.0 | -0.046 | 0.963 | 0.926 |
| no_roles | no role words as targets | 49% | 68% | 248 | 61 | 163 | 54 | 123 | 0 | 2 | 0 | 2% | 4.0 | -0.044 | 0.963 | 0.925 |
| no_faces | no face names | 48% | 67% | 247 | 61 | 171 | 54 | 122 | 0 | 2 | 0 | 2% | 4.0 | -0.044 | 0.963 | 0.925 |
| no_side_split | no war-side split in canonicalization | 48% | 67% | 244 | 58 | 163 | 51 | 123 | 0 | 21 | 0 | 3% | 4.0 | -0.044 | 0.963 | 0.926 |
| no_merge | no embedding merge of targets (names only) | 48% | 66% | 253 | 56 | 167 | 52 | 122 | 0 | 3 | 0 | 2% | 4.0 | -0.051 | 0.962 | 0.927 |
| raw_targets | no target canonicalization | 47% | 64% | 247 | 57 | 167 | 52 | 110 | 3 | 3 | 0 | 2% | 4.0 | -0.054 | 0.962 | 0.927 |
| keep_generic | generic targets kept | 50% | 70% | 259 | 64 | 6 | 57 | 122 | 0 | 3 | 11 | 2% | 4.0 | -0.045 | 0.963 | 0.926 |
| none | no adaptations (raw targets, no faces, generic kept) | 48% | 67% | 259 | 63 | 6 | 57 | 110 | 3 | 3 | 11 | 2% | 4.0 | -0.053 | 0.962 | 0.926 |
| 7b_v2_faces | Qwen2.5-VL-7B + prompt v2 instead of Qwen3-VL-30B + v3 (with faces) | 27% | 44% | 174 | 62 | 339 | 51 | 67 | 2 | 3 | 0 | 3% | 3.0 | -0.098 | 0.967 | 0.934 |
| 7b_v2 | Qwen2.5-VL-7B + prompt v2, no faces | 23% | 38% | 149 | 55 | 485 | 44 | 41 | 2 | 3 | 0 | 2% | 3.0 | -0.095 | 0.967 | 0.934 |
