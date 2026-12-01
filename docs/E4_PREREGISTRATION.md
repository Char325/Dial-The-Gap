# E4 pre-registration: is hubness the hidden bottleneck?

**Drafted:** 2026-11-30. Commit before running `scripts/e4_mechanism.py`.
**Already seen:** recall results of E1, E2, E2b (dev and test), E3 and E3b. **Not yet measured anywhere:** hubness, and how predictable residuals are from captions. E4's hypotheses concern only these unseen quantities, but they were written knowing which settings raise or lower recall; H2 in particular is informed by that, and is read accordingly.

## Background

Moving the clouds (E2) never helped. Removing their dominant directions (E2b) helped a little, and only without CSLS. CSLS, a direct hubness correction, helped more than any dial, and the dial's gains vanished once CSLS was on. Separately, E3 found that dial effects can be forecast from real caption-matched training pairs (P2) but not from pairs simulated with random residuals (P1, P1m). **One explanation covers all of this:** bridged retrieval is limited by hubness, a few candidates that sit close to many queries and crowd the top of every ranking, not by the modality gap.

## Hubness measures

For a pool of 1,000 queries and 1,000 candidates, let N₁₀(c) be the number of queries whose top 10 contains candidate c (expected value 10). Per pool, then averaged over the 5 pools:
- **skew**: skewness of N₁₀ over candidates (primary). Around 0 means no hubness; large positive values mean a few hubs.
- **top-1% share**: share of all top-10 slots taken by the 10 most frequent candidates (no hubness: about 1%).
- **antihubs**: share of candidates that appear in no top-10 list.

## Hypotheses and pass criteria (test split; ΔR is in points of R@10)

**H1 (hubness exists).** With plain retrieval, skew > 1 on all 6 curves (3 configurations × 2 directions).

**H2 (dials act through hubness).** Over all non-CSLS settings below (mean over seeds, change from plain on the same curve), Spearman(Δskew, ΔR@10) ≤ −0.5, pooled over the 6 curves. It must also be stronger, in absolute value, than Spearman(Δgap, ΔR@10) over the same points, where gap = ‖mean(T(x) − z)‖ for the query modality: T is the setting's query-side transform, and x and z are 20,000 fixed training items of the query modality and their first captions. This is "how much of the query's gap the setting closes", the quantity E2 was designed around.

**H3 (ordering).** skew(plain + CSLS) < skew(proj-k30|query|0.4) < skew(plain) on at least 5 of 6 curves.

**H4 (the E3 link).** On the training pseudo-pairs of E3 (same queries, pools and seeds), |skew(P2) − skew(real test, plain)| is smaller than |skew(P1) − skew(real test, plain)| on at least 5 of 6 curves, and likewise against P1m when E3b's α values are available.

**H5 (residuals carry content).** For each training modality, with residual r = x − z − Δ (z = the item's first caption), a ridge regression r ≈ W z (ridge strength 1.0, fitted on 80% of items, at most 50,000; seed 0) explains R² ≥ 0.10 of the residual variance on the held-out 20%. A control with the captions shuffled across items must explain R² < 0.02.

## Settings for H2 and H3

Plain; the mean dial in query, candidate and both modes at λ ∈ {0.2, 0.4, …, 1.4}; proj-k30|query|0.4 (E2b's selected dial); proj-k0|query|1.0 (C3 on the query); cov|both|1.0; plus plain + CSLS and proj-k30|query|0.4 + CSLS for H3. Pools, seeds and the CSLS bank are as in E2.

## How results will be read

- **H1–H3 pass:** hubness is the bottleneck the dials act through. The paper's claim becomes "the modality gap is the wrong target; hubness is the right one".
- **H4 passes:** E3's success and failure have the same cause, and P1 fails because random residuals erase the hub structure.
- **H5 passes:** residuals are not noise. This explains why shifting by the mean leaves the real problem untouched.
- Any failure is reported as is. If H2 fails, the hubness explanation is not supported, whatever H1 and H3 show.

## Fixed after this commit

The measures, k = 10, the settings list, the thresholds, the ridge strength and split, and the seeds. Any change is reported as a deviation.
