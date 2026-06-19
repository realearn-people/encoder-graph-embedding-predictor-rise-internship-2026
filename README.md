# encoder-graph-embedding-predictor-rise-internship-2026
This is a repository that contains an implementation of encoder-graph-predictor, jointly conducted with internship student from MUICT in June 2026.

# Contrary Mining for Assumption-Based Argument Mining

Internship project continuing the line of work on **assumption-based argumentation (ABA) mining** from hotel reviews. This repository hosts the code and the accompanying study report produced during the internship.

---

## Table of contents

- [Overview](#overview)
- [Background](#background)
- [Task definition](#task-definition)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Dataset](#dataset)
- [Method](#method)
- [Evaluation](#evaluation)
- [Results](#results)
- [Report](#report)
- [References](#references)
- [Acknowledgements](#acknowledgements)

---

## Overview

Argument mining aims to extract human arguments and their relations from natural language text. A long-standing gap is that most argument-mining work produces *textual* labels rather than structures that a *formal* argumentation reasoner can compute over. This project targets that gap for **Assumption-Based Argumentation (ABA)** on the concrete domain of hotel reviews.

The overall ABA-mining pipeline consists of three tasks:

1. **Multi-label topic modelling** — map raw review text to `(topic, topic-relevant text, sentiment)` triples.
2. **Topic-relevant inference rule extraction** — build ABA inference rules (heads, supporting literals, assumptions).
3. **Contrary mining** — identify, for each assumption, the propositions that act as its *contraries* and therefore induce attack (undercut) relations.


## Background

In ABA, an argument attacks another when it derives a *contrary* of one of the opponent's assumptions (an *undercut*). Reviews are mapped to ABA as follows: a positive comment about a topic yields a rule head `good_<topic>`, a negative one yields `bad_<topic>`; supporting phrases become propositions (e.g. `clean_room`); and each support is paired with an assumption using an evidential prefix — `no_evident_not_` for positive premises and `have_evident_` for negative ones. A proposition such as `dirty_room` from one review can then act as a contrary of the assumption `no_evident_not_clean_room` from another review, undercutting the positive claim.

Once reviews are expressed as an ABA framework, standard acceptability semantics (via Dung's abstract argumentation) can decide which claims are defensible and explain why — and, in principle, surface reviews whose claims cannot defend against attacks.

This work builds on three prior studies (see [References](#references)):

- **CLAR 2025** — introduced ABA mining, defined the three tasks, and released the `ABA-HotelReviews` corpus.
- **DSAI 2025** — built the first contrary-mining corpus (`ABA-HotelReviews-Contrary`) and benchmarked GPT-4o under various decoding settings.
- **ICONIP 2026** — reframed contrary mining as **neural link prediction** and proposed the `Enc-RGCN-MLP` model.

## Task definition

Contrary mining is treated as **directed link prediction** over an ABA graph. Given an assumption `α` and a candidate proposition `β`, predict whether

```
β ∈ contrary(α)
```

i.e. whether `β` is a contrary of `α` and therefore induces an attack edge `β → α`. The input graph contains observable **inference edges** (from annotated rules); the **attack edges** are the prediction targets and are never shown to the model as input. The setting is a highly imbalanced binary classification problem (true contraries are rare).

## Repository structure

```
<project-folder>/
├── README.md
├── requirements.txt
├── .gitignore
├── data/                 # datasets (not tracked — see "Dataset" below)
│   └── README.md         # how to obtain/place the data
├── src/
│   ├── data/             # loading, preprocessing, ABA-graph construction
│   ├── models/           # Enc-RGCN-MLP and baselines
│   ├── train.py          # training entry point
│   └── evaluate.py       # evaluation entry point
├── notebooks/            # exploratory experiments
├── configs/              # experiment configuration files
├── results/              # metrics, logs, figures (large artefacts ignored)
└── report/               # the internship study report
```

## Installation

Tested with Python `<3.x>`.

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>/<project-folder>

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

## Dataset

This work uses **Hotel Reviews Booking.com** (La Veranda Hotel, Larnaca, Cyprus) and the derived ABA corpora.

- Raw reviews: available on Kaggle — see the citation in [References](#references). **Not redistributed here** due to licensing; download it yourself and place it under `data/`.
- ABA corpora (`ABA-HotelReviews`, `ABA-HotelReviews-Contrary`): obtained from the prior work (see CLAR/DSAI references).

Large data and model files are excluded from version control via `.gitignore`. See `data/README.md` for the exact expected file layout.


## Method

The proposed `Enc-RGCN-MLP` predictor combines text semantics with graph structure in three stages:

1. **Enc** — each node (a proposition or assumption, given as a short string such as `clean_room`) is encoded into a vector with BERT. Embeddings are obtained by mean pooling over token representations; a lightweight LoRA variant is also supported.
2. **R-GCN** — node representations are propagated over the **inference graph** using a relational graph convolutional network, injecting structural context. Attack edges are *not* part of the input graph.
3. **MLP** — for a candidate pair `(β, α)`, the concatenated node vectors `[h_β ‖ h_α]` are passed to an MLP that outputs the probability of a contrary relation; a pair is classified positive when the probability ≥ 0.5.

**Negative sampling.** Because non-contrary pairs vastly outnumber contrary pairs, negatives mix *random negatives* (broad coverage) with *hard negatives* — semantically distant pairs (BERT cosine similarity below a threshold) that are nonetheless not attacks. Positives are subsampled proportionally to the negative set.

## Evaluation

Metrics: **Accuracy, Precision, Recall, F1, ROC-AUC**. Because positives are rare, F1 and AUC are interpreted alongside accuracy. Primary protocol is 5-fold cross-validation with edge-based random splitting; a hold-out split is reported for robustness.

Baselines for comparison:

| Method | Input | Scoring |
|---|---|---|
| Text-TFIDF-LR | text only | TF-IDF pair features → logistic regression |
| Text-BERT-MLP (frozen / fine-tuned) | text only | BERT pair encoding → MLP |
| Text-BERT-CosSim | text only | cosine similarity of BERT representations |
| Graph-BERT-RGCN-MLP (frozen / LoRA) | text + inference graph | BERT → R-GCN → MLP |
| Random | none | uniform random score |

## Results

> Fill in once experiments are stable.

| Model | Accuracy | F1 | AUC |
|---|---|---|---|
| `<baseline>` | `<...>` | `<...>` | `<...>` |
| `Enc-RGCN-MLP` (ours) | `<...>` | `<...>` | `<...>` |

**Note on interpretation.** High scores may partly reflect surface regularities of formulaic proposition strings (e.g. `clean_room` vs `dirty_room`) rather than genuine contrary understanding. Generalization to unseen propositions and new domains should be evaluated explicitly.


## Report

The internship study report lives in [`report/`](report/). Its main purpose is to **archive this study**: motivation, task formulation, method, experiments, results, and discussion of limitations and future work.

## References

1. Racharak, T., Jearanaiwongkul, W., Pooksook, J., Takashima, K. (2025). *Towards Assumption-Based Argumentation Mining in Hotel Reviews.* International Conference on Logic and Argumentation (CLAR 2025), LNAI 15712, pp. 272–290. Springer.
2. Jearanaiwongkul, W., Racharak, T., Pooksook, J. (2025). *Find a Contrary in Hotel Reviews Booking.com: A Corpus Creation for Contrary Mining Task of Assumption-Based Argument Mining.* International Conference on Data Science and Artificial Intelligence (DSAI 2025), pp. 25–44. Springer.
3. Racharak, T., Takashima, K., Jearanaiwongkul, W. (2026). *Contrary Mining as Neural Link Prediction for Assumption-Based Argument Mining.* ICONIP 2026.
4. Hatab, M. (2023). *Hotel Reviews Booking.com: Reviews for a hotel in Larnaca-Cyprus.* Kaggle dataset.

Selected foundational works: Bondarenko et al. (1997) and Gaertner & Toni (2007) on ABA; Dung (1995) on abstract argumentation; Devlin et al. (2019) on BERT; Hu et al. (2021) on LoRA.

## Acknowledgements

This work was carried out during an internship at Tohoku University, supervised by Racharak Teeradaj, continuing the ABA-mining research line cited above. This internship was supported by the DAAD (Deutscher Akademischer Austauschdienst — German Academic Exchange Service).

