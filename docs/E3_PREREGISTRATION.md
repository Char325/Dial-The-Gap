# E3 pre-registration: predicting the gap dial from caption data alone

**Committed:** 2026-11-26, while E2 runs on the test split (job 9655332), before any test-split E2 result was read.
**Already seen:** E1 (dev and test) and E2 on the **dev** split. This rule was written with the dev curves in view, so the dev split is not evidence for it. The **test** split is the only check.

## The question

From training data alone (image–caption and audio–caption pairs, never an image–audio pair), can we predict how recall changes as the gap correction λ is turned up, for each configuration, direction and correction mode?

## What is predicted

For each point of E2's test sweep:

- configuration: B/32 + CLAP, L/14 + CLAP, B/32 native image + CLAP
- direction: image→audio, audio→image
- mode: query, candidate, both
- λ: 0.0, 0.1, …, 1.5
- without CSLS (the CSLS curves are not predicted)

the predicted quantity is **ΔR(λ) = R(λ) − R(0)**, for R@10 (primary) and R@1 (secondary), averaged over the 3 seeds.

## Data the rule may use

Allowed: projected COCO **train** images and AudioCaps **train** audio (through the same heads and seeds as E2), their anchor caption vectors, and everything derived from these (Δ, residuals, query banks).
Not allowed: any VGGSound vector, paired or unpaired, train or test, and any E2 result.

## The rule (primary: P1, caption-based pseudo-partners)

The unseen partner of each training query is simulated from that query's own caption, as the proposal states ("each item's caption as a stand-in for its unseen partner").

For a query modality Q with partner modality P (image→audio: Q = image, P = audio; and the reverse):

1. Take 1,000 training items of modality Q per pool, 5 pools, drawn with a fixed seed (0). Their projected vectors are the queries **q_i**; z_i is the anchor vector of one of their captions (the first by row order).
2. Build each query's pseudo-partner in modality P from its caption:
   **p_i = N(z_i + Δ_P + r_j)**
   where Δ_P is the P modality's gap and r_j = (x_j − z_j) − Δ_P is the residual of a training pair j of modality P, drawn at random (fixed seed 0). N renormalizes to the unit sphere.
3. Run exactly the E2 sweep on (q_i, p_i): the same modes, the same λ grid, the same shift N(x − λΔ), the same recall@k code (`evaluate_direction`), with Δ_Q and Δ_P from training pairs, as in E2.
4. The prediction for each point is the simulated ΔR(λ), averaged over the 3 seeds.

**Assumption, stated in advance:** a residual drawn from one item behaves like the residual a real partner would have. This ignores any dependence between an item's content and its residual. If P1 fails, this is the first suspect.

## Secondary rule (P2, reported regardless of the outcome)

The same, but each query's partner is a real **training** vector of modality P: the item whose anchor caption is most similar (cosine) to the query's caption. This tests the same idea with real vectors instead of simulated ones.

## Baselines the rule must beat

- **B0, no change:** predict ΔR = 0 everywhere.
- **B1, gap size:** predict ΔR = −λ · ‖Δ_query‖ for query and both modes, and 0 for candidate mode (sign always negative; size grows with the query's gap).

## How the prediction is scored (test split only)

1. **Sign accuracy** of ΔR@10, over points where the observed |ΔR@10| exceeds twice its seed standard deviation (smaller changes are treated as noise and excluded). Compared with B0's and B1's sign accuracy over the same points (B0 scores the majority sign).
2. **Spearman correlation** between predicted and observed ΔR@10 over all points (3 configurations × 2 directions × 3 modes × 15 non-zero λ values = 270 points). Compared with B1's correlation.
3. **Best λ:** for each of the 18 curves, the λ with the highest predicted ΔR@10 against the observed one. A hit means within 0.2.
4. **Mode ordering:** for each configuration and direction, whether the prediction orders |ΔR@10| at λ = 1 the same way as observed across query, candidate and both.

Because absolute recall on pseudo-pairs will differ from VGGSound recall, the scoring above uses signs, ranks and positions, not absolute sizes. Absolute predicted and observed values are reported alongside, without being scored.

## Success criteria

E3 counts as a success if, on the test split, P1:
- has higher sign accuracy than both B0 and B1, **and**
- has Spearman ρ ≥ 0.5 between predicted and observed ΔR@10, **and** higher than B1's.

Anything else is reported as a failure of the prediction, with E4 used to locate which step broke: the margin explanation, or the caption-based stand-in.

## Qualitative predictions stated now (from theory, also checked on test)

1. Candidate-only correction changes recall less than query-only correction, in every configuration and direction. Before renormalization, a candidate shift adds the same amount to every candidate's score for a given query.
2. "Both" stays close to "query only".

## What will not change after this commit

The pool size, seeds, λ grid, the choice of R@10 as the primary metric, the noise threshold (2 × seed std), the success criteria, and P1 as the primary rule. Any later change is reported as a deviation from this plan.
