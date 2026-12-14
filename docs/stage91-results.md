# Stage 91 — archived development results

Source: stage91_review_package.zip, stage91_report.md and stored CSVs. Original evaluation used the existing model bank and chronological replay. These are historical results, not a new run of the consolidated library.

| APIGraph policy (Temporal, k=2 unless periodic) | E1 errors / count | E1_RV errors / count |
|---|---:|---:|
| Natural F | 2091 / 3 | 2122 / 3 |
| Natural w | 2178 / 6 | 2095 / 6 |
| Natural C | 2284 / 3 | 2037 / 4 |
| Natural U | 2284 / 3 | 2168 / 4 |
| Natural performance | 3210 / 1 | 3434 / 1 |
| Controlled performance | 2821 / 1 | 2803 / 1 |
| Controlled F | 2091 / 3 | 2122 / 3 |
| Controlled Age-3 | 1803 / 12 | 1946 / 12 |
| Controlled Age-6 | 1861 / 6 | 2012 / 6 |
| Controlled Age-9 | 2441 / 4 | 2388 / 4 |
| Controlled Age-12 | 2364 / 3 | 2397 / 3 |

Controlled first decision: February 2016; activation March 2016. Counts include common initial UPDATE. Natural and controlled F coincide here; this is not independent replication. Controlled F vs Age-12 error reductions: 11.55% and 11.47%, respectively. Natural F vs Periodic-3: 72.73% fewer updates, 4 and 1 more errors, respectively.

Across 8 E1/E1_RV settings, F-Temporal achieves fewer updates and nonworse loss in 6/32 comparisons for ordinary periodic and 6/32 for common-first-update Age baselines. The 32 comparisons share streams and are not independent. Same primary multiplier comparisons with performance have no equal-count environments; superiority at equal resources remains unproven. PAPE archived errors are used for APIGraph; UnlabeledLoss proxies elsewhere. F→C/U weighting changed 1645 pairwise order agreements (741 improved, 904 lost; dependent pairs). F Temporal vs Instant jointly improved error/count in 5/8 natural settings, tied 2/8, did not meet criterion 1/8.

Next validation: isolate residual, co-leaf, subtraction and boundary contribution, and compare with performance and age under common resource constraints as a separate diagnostic. Preserve unconstrained natural policy and avoid post-hoc threshold selection. No raw data or model weights are included.
