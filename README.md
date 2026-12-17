# Dial the Gap

Modality gap as a controlled variable in bridged alignment.

Bridged alignment links modalities that were never paired directly by aligning each one to a shared text anchor. This project asks when that breaks down. We study one known source of error, the modality gap, by shifting each modality toward its text anchor by an estimated gap vector scaled by a strength `λ`, and measuring retrieval on image–audio pairs never seen in training.


## Idea in brief

- Embeddings from each encoder are shifted toward the text anchor: `x_λ = N(x − λΔ_A)`, `y_λ = N(y − λΔ_B)`, where `Δ_A`, `Δ_B` are mean gap vectors estimated from modality–text pairs only and `N` renormalizes to the unit sphere. `λ = 0` is plain bridging and `λ = 1` is full correction.
- For a fixed query, only the query-side correction can change the ranking. The paper proves this exactly (Proposition 1), and the experiments agree.
- A predictor built from text-paired data alone forecasts the change in recall. It recovers the image→audio trend but overestimates its size.
- We estimate `N*`, the number of directly paired image–audio examples that matches a bridge.

## Setup

| Item | Choice |
|---|---|
| Modalities | image and audio, bridged through text |
| Encoders | frozen CLIP and CLAP (ViT-B/32 and ViT-L/14 with LAION-CLAP in the larger evaluation) |
| Gap estimation | COCO (image–caption) and Clotho (audio–caption) |
| Evaluation | held-out VGGSound image–audio pairs: 2,976 clips (main) and 7,726 clips (larger evaluation) |
| Metrics | instance-level and class-level recall@k |
| Baselines | plain bridging, C3-style per-modality centering, direct training on `n` pairs, bridge fine-tuned on `n` pairs |

## Experiments

| ID | Question | Main result |
|---|---|---|
| E1 | Emergent retrieval and gap correction | Bridging is far above chance. Correction raises image→audio class-level R@10 from 0.19 to 0.25 and barely moves audio→image. |
| E2 | Gap dial and asymmetry (`λ` sweep, query / candidate / both) | About 85% of the image→audio gain comes from the query side. Candidate-only correction does nothing. |
| E3 | Prediction from text-paired data | Image→audio trend recovered (Spearman 0.88), size overestimated by up to about 2×, audio→image not predicted. |
| E4 | Margin check | The worst-case survival bound is vacuous. Flips concentrate at small margins. Proxy margins are too optimistic. |
| E5 | Value of a bridge (`N*`) | Roughly 1,000–2,000 pairs when train and test are class-disjoint or leakage-filtered, and 50–200 under a random split. |
| Larger evaluation | Replication on 7,726 clips, three encoder configs | The `λ = 1` shift gave under one point. CSLS gave larger gains than the gap shift. The bridge-value result replicates in direction. |

The headline image→audio gain does not reproduce on the larger evaluation, so we treat the effect as fragile. The paper discusses this in the limitations section.

### Headline numbers (2,976-clip evaluation)

| Method | Image→audio cls@10 | Audio→image cls@10 |
|---|---|---|
| Plain (`λ = 0`) | 0.190 | 0.275 |
| Anchor shift (`λ = 1`) | 0.251 | 0.281 |
| C3-style centering | 0.253 | 0.295 |

## Repository layout

```
.
├── paper/
│   ├── dial_the_gap.tex      # ICML 2025 format
│   ├── references.bib
│   └── figs/                 # dial_A.pdf, dial_B.pdf, e5_A.pdf, e5_B.pdf
├── README.md
└── ...                       
```


## Reproducing the experiments


```bash
# 1. Environment
#    pip install -r requirements.txt
# 2. Download data (COCO, Clotho, VGGSound) and build the manifests
     python coco_manifest.py
     python clotho_manifest.py
     python vgg_manifest.py
 
# 3. Estimate gap vectors from COCO and Clotho
    python e1.py ...
# 4. Run an experiment, for example the dial sweep
    python e2.py/e3.py/...
```

Data:
- COCO: https://cocodataset.org
- Clotho: https://github.com/audio-captioning/clotho-dataset
- VGGSound: https://www.robots.ox.ac.uk/~vgg/data/vggsound/

