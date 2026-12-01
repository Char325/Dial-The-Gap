# E3b pre-registration: difficulty-matched pseudo-partners

**Drafted:** 2026-11-30, after the E3 test results were read. Commit this file before running `scripts/e3b_predict.py`.

## Why this follow-up exists, and what it can and cannot show

On the test split, E3's primary rule P1 failed its pre-registered criteria (sign accuracy 66% against the majority-sign baseline's 70%; Spearman 0.34 against a required 0.5 and B1's 0.43). The secondary rule P2 met them on ΔR@10 (86%, 0.72) but not on ΔR@1.

One pattern stood out: at λ = 0, P1's pseudo-pairs were far easier than the real task (R@10 42–80%), while P2's matched it (20–25%, against 22–25% on VGGSound). **Hypothesis H:** P1 failed because its simulated retrieval problem was too easy, not because simulating partners from captions is wrong. A shift behaves differently when the right answer already sits near the top.

**Honest limits.** H was formed after looking at the E3 test results, and E3b is scored against the same E2 test curves. Pre-registering the rule fixes the method before it is run, but it cannot make the test split fresh. E3b is therefore **weaker evidence than E3**: a passing result supports H; it does not undo E3's failure, which stays reported as is. A clean confirmation needs curves that nobody has seen yet (for example the VGGSound-train evaluation planned for E5).

E3b concerns *predicting* the dial. It does not try to make the dial improve retrieval.

## The rule (P1m: P1 with matched difficulty)

Everything is as in E3's P1 (same queries, pools, seeds, residual draws, sweep, recall code), except the residual is scaled:

  **p_i = N(z_i + Δ_P + α · r_j)**

with one scale α per (configuration, direction, seed), chosen as follows, using training data only:

1. Build the P2 pairs for that configuration, direction and seed exactly as in E3, and compute their R@10 at λ = 0 (no shift, no CSLS). This is the **target**. It uses only training items, so no VGGSound value enters.
2. Find α in [0, 8] by bisection (20 steps) so that the P1m pairs' R@10 at λ = 0 equals the target. The residual draws j are fixed (seed 0, as in E3), so only α changes. Larger α means a noisier partner and a harder problem.
3. Run the E3 sweep on the P1m pairs with that α. The prediction is the simulated ΔR(λ), averaged over seeds.

The α values and the achieved λ = 0 recall are reported. If the target cannot be reached within [0, 8], the closest α is used and this is reported.

## Allowed data

The same as E3: projected COCO train images and AudioCaps train audio, their anchor captions, and quantities derived from them. No VGGSound vector, and no E2 or E3 result, is used to build P1m. (VGGSound's recall level of 22–25% is **not** the calibration target: the P2 recall is.)

## Scoring and success

Identical to E3: the same four scores against E2 test without CSLS, R@10 primary and R@1 secondary, the same noise threshold (2 × seed std), the same baselines (B0 majority sign, B1 gap size), and the same tie handling as the E3 code (tied predicted modes are skipped and counted).

**E3b supports H if P1m**:
- has higher ΔR@10 sign accuracy than B0 and B1, **and**
- has Spearman ρ ≥ 0.5 on ΔR@10, higher than B1's, **and**
- has a higher Spearman than E3's P1 (0.335).

If P1m fails, H is not supported: making the pseudo-pairs as hard as the real task does not rescue caption-simulated partners, and the residual assumption stated in E3 (a random residual behaves like a real partner's) becomes the main suspect for E4.

P1 and P2 from E3 are recomputed by the same script and printed beside P1m for reference. Their numbers should match E3 exactly.

## What will not change after this commit

The calibration target (P2's λ = 0 R@10), the α search range and method, the success criteria above, and R@10 as the primary metric. Any later change is reported as a deviation.

RESULTS
H not supported: calibration exact, P1m Spearman 0.305 against P1's 0.335.
P2 remains the only rule that works.git add docs/E3B_PREREGISTRATION.md
The residual assumption is now the leading suspect, which hands off to E4.
