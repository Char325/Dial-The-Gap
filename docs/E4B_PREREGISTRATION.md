# E4b pre-registration: how does CSLS help, if not by flattening hubs?

**Drafted:** 2026-11-30, after E4. Commit before running `scripts/e4b_csls.py`.
**Status:** follow-up to a failed hypothesis (E4 H3), so this is exploratory. None of the quantities below has been measured yet.

## Background

CSLS raises R@10 by about 1 point on every curve, yet in E4 it did not lower the hub score (skewness of N₁₀) on 5 of 6 curves. **Idea:** CSLS does not reduce *how much* hubness there is; it changes *which* candidates are hubs. It demotes candidates that are close to everything in the training data and so frees top-10 slots for true partners that plain cosine never retrieved.

## Measures (test split, plain vs plain + CSLS, per pool of 1,000, averaged over pools and seeds)

- **Hubs:** the 10 candidates (1%) with the highest N₁₀.
- **Antihubs:** candidates with N₁₀ = 0 under plain retrieval.
- **Rescued queries:** queries whose true partner is in the top 10 with CSLS but not with plain retrieval. **Lost queries:** the reverse.

## Predictions (6 curves: 3 configurations × 2 directions)

- **F1, hubs are replaced:** the overlap (Jaccard) between plain hubs and CSLS hubs is below 0.5 on at least 5 of 6 curves.
- **F2, old hubs are demoted:** the share of top-10 slots held by plain hubs falls by at least half under CSLS, on at least 5 of 6 curves.
- **F3, training data identifies test hubs:** Spearman(CSLS penalty, plain N₁₀) ≥ 0.5 on all 6 curves. The penalty is computed from training queries only.
- **F4, rescues come from antihubs:** among rescued queries, the share whose true partner was an antihub under plain retrieval is at least twice the overall antihub share, on at least 5 of 6 curves.

Reported descriptively: rescued vs lost query counts; the share of rescued queries whose plain top 10 contained at least one plain hub.

## Reading

- **F1–F3 pass:** CSLS works by using training data to spot and demote the test hubs, while new hubs take their place. Total hubness stays similar, which explains E4 H3.
- **F4 passes:** the recall gain comes from partners plain cosine never ranked; hubness was hiding them.
- **Failures** are reported as is, and CSLS's mechanism stays an open question in the paper.

## Fixed after this commit

The hub definition (top 1%), k = 10, the thresholds, the settings (plain vs plain + CSLS, E2's bank and k), the seeds and the pools.
