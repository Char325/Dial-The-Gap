# E5 pre-registration: the value of the bridge, and a fresh re-test

**Drafted:** 2026-12-02, while the VGGSound train shards were being prepared and before any of their clips was encoded or evaluated. Commit before running `scripts/e5_bridge_value.py` or `scripts/e5b_confirm.py`.

## Fresh data and split (src/dtg/fresh.py)

The clips are VGGSound **train**-split clips from Loie/VGGSound shards 00 and 01. Clips whose YouTube ID appears in AudioCaps are dropped during prep.

- **Split:** group the clips by YouTube ID, shuffle the IDs with seed 0, and fill the **holdout** with whole IDs until it holds 3,000 clean clips. A clip is clean if its CLAP audio has cosine < 0.95 with every AudioCaps train and val clip, the same check the test set had. Everything else is the **direct-pair pool**.
- **Written once:** the split goes to `manifests/e5_holdout_ids.txt` and `e5_pool_ids.txt` the first time it is needed, and is only read after that.
- **What the holdout is for:** only E5a's "fresh" evaluation and E5b. No setting is tuned on it.

## E5a: what is the bridge worth?

- **Methods.** For each encoder pair (B/32 + CLAP, L/14 + CLAP) and seeds 0, 1, 2:
  - **bridge:** the existing bridge heads, using 0 image–audio pairs;
  - **direct:** new image and audio heads, with the same architecture and output size as the bridge heads, trained from scratch on n pool pairs with InfoNCE (temperature 0.05) for 2,000 steps, batch 256, lr 1e-3 with a cosine schedule, weight decay 1e-4;
  - **bridge + n:** the bridge heads fine-tuned on the same n pairs, for 1,000 steps at lr 1e-4.
- **n** ∈ {10, 100, 1,000, 10,000, all}, dropping any n larger than the pool. For each seed the n pairs are the first n of one fixed shuffle, so the sets are nested.
- **No model selection.** No validation data, no early stopping and no tuning: the step counts above are fixed now.
- **Evaluation.** R@1/5/10 without CSLS, both directions, on (a) the VGGSound test split used in E1–E4, with its pools, and (b) the fresh holdout, 5 pools of 1,000.
- **Headline.** **N\***, the smallest n at which direct heads reach the bridge's R@10, interpolated in log n and reported per pair, direction and evaluation set. Also reported: whether bridge + n beats both the bridge and direct heads at the same n.
- **Stated in advance:** direct heads are trained on VGGSound itself (in-domain), while the bridge never saw VGGSound. The comparison therefore favours the direct heads, and any N\* is conservative for the bridge.

No pass/fail is set for E5a: it is a measurement.

## E5b: do the main claims hold on fresh data?

E5b runs on the fresh holdout with the same configurations (both pairs plus native B/32 images), seeds, pools, dials, CSLS bank and hubness measure as E2–E4. Settings: the mean dial in 3 modes at λ ∈ {0.1, …, 1.5}; proj-k30|query|0.4; proj-k0|query|1.0; cov|both|1.0; plain + CSLS; proj-k30|query|0.4 + CSLS. Each claim below was observed on the test split; on the fresh holdout it is **confirmed** if:

| | Claim (source) | Confirmed if |
|---|---|---|
| C1 | Shifting candidates matters less than shifting queries (E2) | \|ΔR@10\| candidate < query at λ = 1 on ≥ 5 of 6 curves |
| C2 | The mean dial does not help (E2) | mean over curves of ΔR@10 at query λ = 1 ≤ 0, **and** no mode reaches ΔR@10 > +0.5 at λ = 1 on any curve |
| C3 | The projection dial helps a little (E2b) | mean ΔR@10 of proj-k30\|query\|0.4 > 0, positive on ≥ 4 of 6 curves |
| C4 | CSLS helps (E1/E2) | ΔR@10 of plain + CSLS > 0 on all 6 curves |
| C5 | The projection dial adds nothing on top of CSLS (E2b) | mean over curves of R@10(dial + CSLS) − R@10(CSLS) ≤ +0.1 |
| C6 | Hubness change predicts recall change better than gap change does (E4 H2) | Spearman(Δskew, ΔR@10) ≤ −0.5 and stronger in absolute value than Spearman(Δgap, ΔR@10), over E4's settings |
| C7 | Caption-matched training pairs forecast the dial; simulated ones don't (E3) | E3's saved training-only forecasts, scored on the fresh mean-dial curves: P2 Spearman (ΔR@10) ≥ 0.5 and above P1's |

Each claim is reported as confirmed or not confirmed, with its numbers. C7 is the clean test that E3b lacked: the forecasts were fixed before the holdout existed.

## Fixed after this commit

The split rule and seed, the holdout size, the training recipes and step counts, the n grid, the settings and every threshold above. Any change is reported as a deviation.
