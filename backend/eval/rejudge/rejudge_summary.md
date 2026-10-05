# 重判結果總表

old = 原報表（snippet、未固定 temperature）；control = snippet + temperature 0；full = 完整原文 + temperature 0

| 報表 | 題數 | faith old | faith control | faith full | CP old | CP control | CP full | 找不回原文段數 |
|---|---|---|---|---|---|---|---|---|
| caigentan_baseline | 12 | 0.417 | 0.250 | 1.000 | 0.585 | 0.539 | 0.863 | 0 |
| caigentan_rewrite | 12 | 0.167 | 0.250 | 1.000 | 0.514 | 0.519 | 0.865 | 0 |
| caigentan_rerank | 12 | 0.083 | 0.250 | 1.000 | 0.589 | 0.575 | 0.892 | 0 |
| caigentan_rerank_desktop | 12 | 0.167 | 0.250 | 1.000 | 0.560 | 0.575 | 0.892 | 0 |
| caigentan_both | 12 | 0.167 | 0.250 | 1.000 | 0.559 | 0.575 | 0.892 | 0 |
| caigentan_qwen3 | 12 | 0.333 | 0.167 | 1.000 | 0.519 | 0.539 | 0.863 | 0 |
| caigentan_deepseek-r1 | 12 | 0.167 | 0.333 | 0.917 | 0.520 | 0.539 | 0.863 | 0 |
| caigentan_phi4 | 12 | 0.250 | 0.333 | 0.917 | 0.509 | 0.539 | 0.863 | 0 |
| caigentan_deepseek_baseline | 12 | 0.167 | 0.167 | 0.750 | 0.562 | 0.539 | 0.863 | 0 |
| zen_finalconfig | 12 | 0.250 | 0.167 | 0.833 | 0.573 | 0.607 | 0.827 | 0 |
