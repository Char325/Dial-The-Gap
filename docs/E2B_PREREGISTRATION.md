# E2b pre-registration: dials that change shape, not just position

**Drafted:** 2026-11-30. Commit before running `scripts/e2b_dials.py --split dev`.
**Already seen:** E1, E2 (dev and test), E3, E3b. These motivated E2b, so E2b's test result is the only evidence it produces. Dev results are used to choose settings, never as evidence.

## Question

E2 showed that shifting each modality by its mean offset Δ never meaningfully improves bridged retrieval: the offset adds only a small per-candidate bias (spread ≈ 0.025–0.03 against a score spread ≈ 0.10). E3b suggested that the part of each item that does not match its caption carries content structure. **Can a correction that acts on the shape of each modality's cloud, not only its mean, improve image↔audio retrieval?**

## Dials (src/dtg/dials.py)

All are fitted per modality on **training** data only: the projected training items of that modality and their anchor captions (COCO for images, AudioCaps for audio). Strength λ ∈ {0.2, 0.4, 0.6, 0.8, 1.0}; modes query, candidate, both, as in E2.

- **mean (reference):** E2's N(x − λΔ).
- **cov (CORAL):** T(x) = μ_T + C_T^½ C_x^−½ (x − μ_x), which maps the modality's mean and covariance onto the captions'. Dial: N((1 − λ)x + λT(x)). Covariances are shrunk: C ← 0.9 C + 0.1 (tr C / d) I. With the identity in place of the covariance term this reduces to the mean dial.
- **proj (all-but-the-top):** N(x − λ(μ_x + U_k U_kᵀ(x − μ_x))), removing the modality mean and its top-k principal directions, k ∈ {0, 1, 3, 10, 30}. k = 0 is C3 centering.

Configurations, seeds, pools and recall code are the same as E2. CSLS, when used, uses the training query bank transformed by the query-side dial.

## Selection on dev (fixed rule; no test data)

On the dev split, without CSLS, every setting is run for every configuration, direction and seed. Gain = R@10(setting) − R@10(plain), paired by seed and averaged over seeds.

1. **Global new dial (primary):** the single (dial ∈ {cov, proj}, k, mode, λ) with the highest gain averaged over the 6 curves (3 configurations × 2 directions).
2. **Global mean dial (reference):** the same rule restricted to the mean dial.
3. **Per-curve new dial (secondary):** for each curve, its best cov or proj setting.

The selection is written to `runs/results/e2b/dev/selection.json`. Commit it before the test run.

## Test (once)

Only plain and the selected settings are evaluated on the test split, with and without CSLS.

A setting **helps** on a curve if its mean paired gain in R@10 is positive and larger than twice the standard deviation of the paired gain over the 3 seeds.

**Success (primary):** the global new dial, without CSLS, helps on at least 4 of the 6 curves **and** its mean gain over the 6 curves is at least +0.5 points R@10.

Reported as secondary, whatever the outcome: whether the global new dial's mean gain exceeds the global mean dial's; the per-curve selections; all settings with CSLS, against plain + CSLS.

## How results will be read

- **Success:** shape, not position, is what a correction must target in bridged retrieval. This would be the first positive dial result.
- **Not met:** neither moving nor reshaping the clouds helps. Together with E2, this supports the claim that bridged retrieval is limited by the content mismatch between modalities, not by the modality gap's geometry. That points E4 at the residuals.

## Fixed after this commit

The dial definitions, shrinkage, λ and k grids, the selection rule, R@10 as the metric, the 2 × seed-std threshold and the success criteria. Any change is reported as a deviation.
