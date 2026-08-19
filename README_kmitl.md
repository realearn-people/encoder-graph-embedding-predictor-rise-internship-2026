# aba-mining-tasks-graph-embedding-kmitl-internship-2026

Research project exploring Knowledge Graph Embedding (KGE) models for Assumption-Based Argumentation (ABA) relation prediction. Conducted jointly with an internship student from KMITL (April – June 2026).

## Task

Given a triple `(head, ?, tail)`, predict the ABA relation — **CONTRARY_TO**, **NOT_CONTRARY**, or **SUPPORT** — between nodes derived from hotel review arguments.

## Dataset

**`data/input_data/hotel_contrary_dataset_support.csv`**

| Relation | Count | % | Meaning |
|---|---|---|---|
| NOT_CONTRARY | ~86,873 | ~93.9% | Body pairs that are not contrary to each other |
| CONTRARY_TO | ~4,776 | ~5.2% | Body pairs where one is contrary to the other |
| SUPPORT | ~804 | ~0.9% | Body → claim inference edges |

Domains: **staff**, **price**, **check-in**, **check-out**

Split: stratified by `domain × relation` (80 / 10 / 10 train / val / test).  
Groups with fewer than 10 rows go entirely into train to avoid empty val/test splits.

## Models

### KGE Models (PyKEEN)

All five models share the same training configuration:
- Optimizer: Adam (lr = 0.0001)
- Loss: NSSALoss (adversarial temp = 0.5)
- Negative sampling: relation corruption only (3 negatives per positive)
- Training loop: sLCWA
- Early stopping: patience 10, frequency 10 epochs

| File | Model | Scoring function | Symmetry |
|---|---|---|---|
| `models/sup_rotate.py` | RotatE | `\|h ∘ r - t\|` (complex rotation) | symmetric + antisymmetric |
| `models/sup_complex.py` | ComplEx | `Re(hᵀ · diag(r) · conj(t))` | symmetric + antisymmetric |
| `models/sup_distmult.py` | DistMult | `sum(h * r * t)` | symmetric only |
| `models/sup_convkb.py` | ConvKB | convolutional over `[h, r, t]` | asymmetric |
| `models/sup_transe.py` | TransE | `\|h + r - t\|` (translation) | neither |

Each training script produces:
- `visualization_data.csv` — scored triples with 2D PCA entity coordinates
- `aba_tree_structure.csv` — ABA tree (claim → body → attacker with scores)
- `entity_embeddings.cs   devv` — full embedding matrix (one row per entity)
- `trained_model_<Model>.pkl` — saved model weights (for ensemble)
- `triples_factory_<Model>.pkl` — entity/relation ID mapping
- `relation_eval_ranked.csv` — per-triple relation ranking results
- `negative_samples.csv` — all negative triples generated during training

### LR Baselines

| File | Description |
|---|---|
| `models/lr_baseline.py` | Logistic Regression on KGE entity embeddings; tries 4 feature strategies: concat, diff, hadamard, all |
| `models/lr_onehot.py` | Logistic Regression on one-hot entity encoding (no KGE embeddings needed) |

`lr_baseline.py`: set `SOURCE_MODEL` at the top to choose which KGE model's embeddings to use (`"rotate"`, `"complex"`, `"distmult"`, `"convkb"`, `"transe"`).

### Calibrated Ensemble

**`models/caliensemble.py`** combines all 5 KGE models via Platt scaling:

1. Score all `(h, t)` pairs with each model across all 3 relations
2. Fit one binary logistic calibrator per relation per model (5-fold CV on train set)
3. Average calibrated probabilities across models in the ensemble
4. Report metrics for every model subset (1-model through 5-model combinations)

### GNN Baselines (plain, homogeneous graph)

| File | Description |
|---|---|
| `models/graph_construction.py` | Builds the plain homogeneous graph: 800 unique ABA entities as nodes, one-hot node features, a single (untyped) edge for every `(head, tail)` pair. Reuses the exact stratified train/val/test split from the KGE scripts. |
| `models/gnn_common.py` | Shared GCN/GAT/GraphSAGE encoder + edge classifier, training loop, and metrics (Accuracy, macro Precision/Recall/F1, macro one-vs-rest AUC) — same methodology `compare_all_models.py` uses for LR. |
| `models/gcn.py` / `models/gat.py` / `models/graphsage.py` | Train each encoder end-to-end on the 3-class relation classification task (`(head,?,tail)` → CONTRARY_TO / NOT_CONTRARY / SUPPORT). |

Unlike the R-GCN baseline, these convolutions see one untyped edge — no relation-aware
message passing and no BERT text features — which is the point: they're the "plain,
homogeneous" step before the heterogeneous/typed-graph R-GCN comparison. Current test
results (see `compare_all_models.png`):

| Model | Accuracy | Macro-F1 | AUC |
|---|---|---|---|
| GCN | 0.945 | 0.576 | 0.682 |
| GAT | 0.945 | 0.576 | 0.685 |
| GraphSAGE | 0.911 | 0.469 | 0.882 |
| BERT-RGCN (frozen, Takashima baseline) | 0.938 | 0.857 | 0.987 |

Each run saves to `outputs/<model>_gnn_output/`: `entity_embeddings.csv`, `test_predictions.csv`
(per-triple predicted class + softmax probabilities), and `metrics.json`.

### R-GCN and HAN on a Heterogeneous Graph (typed nodes + typed edges)

| File | Description |
|---|---|
| `models/graph_construction_hetero.py` | Builds the typed graph on top of `ABAHomogeneousGraph` (same entities, features, split). Node types — `claim` / `body` / `attacker` — come from the naming convention already used for the ABA tree (`sup_transe.py::get_node_level`). Edge types are the **structural** `(head_type, tail_type)` pairs observed in the data (`attacker→body`, `body→body`, `attacker→claim`, `body→claim`, + reverses) — not the relation label itself. |
| `models/rgcn_common.py` | R-GCN encoder (`torch_geometric.nn.RGCNConv`, relation-aware) + the same edge classifier / training loop / metrics as `gnn_common.py`. |
| `models/rgcn.py` | Trains R-GCN end-to-end on the typed graph. |
| `models/han_common.py` | HAN encoder (`torch_geometric.nn.HANConv`, node-level + semantic-level attention) on the **identical** typed graph/edges as R-GCN — same `x_dict`/`edge_index_dict` built straight from `ABAHeteroGraph`'s edges, same classifier head, split, and metrics — so the only variable is the encoder. |
| `models/han.py` | Trains HAN end-to-end on the typed graph. |

**Why edge types are structural, not the relation label:** using CONTRARY_TO/NOT_CONTRARY/SUPPORT
as the R-GCN/HAN edge type would leak the prediction target into the graph structure. Verified in
the data: `SUPPORT` occurs **iff** `tail_type == claim`, with zero exceptions — node type alone
already determines SUPPORT vs. not. So node type is safe to expose (it's a property of the
data, not the specific label being predicted); the 3-way classification stays a decoder task on
top of the encoder's node embeddings, exactly like the plain GCN/GAT/GraphSAGE models.

Test results:

| Model | Accuracy | Macro-F1 | AUC | Note |
|---|---|---|---|---|
| GCN (plain) | 0.945 | 0.576 | 0.682 | |
| R-GCN (typed, ours) | 0.948 | 0.663 | 0.878 | CONTRARY_TO recall only 2.5% — attacker→body edges are ~34:1 imbalanced, worse than the dataset average |
| HAN (typed, ours) | 0.903 | 0.772 | 0.934 | Same graph as R-GCN. CONTRARY_TO recall 54.6% (vs. R-GCN's 2.5%) — attention over neighbors handles the attacker→body imbalance far better than R-GCN's fixed per-relation weight matrix |
| **HAN + BERT (typed, ours)** | 0.892 | **0.809** | **0.967** | `models/han_bert.py` — identical graph/edges/split/classifier as HAN, only node features change: frozen `bert-base-uncased` mean-pooled over each entity's (readable) name instead of one-hot (`models/bert_node_features.py`). Closes ~45% of the F1 gap and ~50% of the AUC gap to the BERT-RGCN baseline below, confirming text features were the missing ingredient — accuracy dips slightly because sqrt-balanced class weights trade some NOT_CONTRARY accuracy for much better CONTRARY_TO/SUPPORT recall |
| BERT-RGCN (Takashima baseline) | 0.938 | 0.857 | 0.987 | has BERT text features + relation-aware R-GCN message passing |

Run `python models/han_bert.py` (needs `transformers` — see requirements.txt). BERT embeddings
for the 800 entities are computed once and cached to `outputs/bert_node_embeddings.pkl`.

**K-fold confirmation** (`models/han_kfold.py`) — reruns both HAN and HAN+BERT across 5
stratified folds (not just the one train/val/test split above) to check the gain isn't a split
artifact; reports mean ± std Accuracy/F1/AUC per variant to `outputs/han_kfold_output/kfold_summary.json`.
Confirmed — the gain holds across every fold with tight variance:

| Model | Accuracy | Macro-F1 | AUC |
|---|---|---|---|
| HAN (5-fold) | 0.9106 ± 0.0044 | 0.7794 ± 0.0041 | 0.9428 ± 0.0028 |
| HAN + BERT (5-fold) | 0.8932 ± 0.0014 | **0.8103 ± 0.0013** | **0.9693 ± 0.0024** |

```bash
cd models
python han_kfold.py
```

### Multi-Task T5 (text-generation reformulation)

| File | Description |
|---|---|
| `models/t5_multitask.py` | Fine-tunes one T5 (`t5-small`) on two text-generation tasks sharing an encoder-decoder, distinguished by prompt prefix: **`attack-predict`** (head/tail → `"yes"`/`"no"`, i.e. is this a CONTRARY_TO edge) and **`relation-generate`** (head/tail → `"CONTRARY_TO"`/`"NOT_CONTRARY"`/`"SUPPORT"` as a generated string instead of a softmax class). Every edge is preprocessed into an `(input_text, target_text)` pair for each task before training — the "string generation" reformulation of the classification target used everywhere else in this repo. Attack-predict acts as an auxiliary task for the harder 3-way relation-generate task; early stopping selects on val relation-generate macro-F1. Reuses the same stratified split as every other model. |

Run:

```bash
cd models
python t5_multitask.py
```

Saves to `outputs/t5multitask_output/`: `test_predictions_relation.csv`, `test_predictions_attack.csv`
(per-example generated string + correctness), and `metrics.json` (accuracy/precision/recall/F1 for
both tasks + confusion matrices).

### Confusion Matrix Analysis (top-3 KGE models)

| File | Description |
|---|---|
| `models/kge_confusion_matrix.py` | Loads the saved `trained_model_<Model>.pkl` + `triples_factory_<Model>.pkl` for the top-3 KGE models by Macro-H@1 (ComplEx, RotatE, ConvKB — no retraining) and re-scores every test triple's 3 candidate relations with `score_hrt()`, taking the argmax as the predicted label — `relation_eval_ranked.csv` only stores the *rank of the true relation* under filtered evaluation, so it can't build a genuine prediction on its own. Saves per-model confusion matrices + classification reports. |

Test results (rows = Actual, cols = Predicted):

| Model | Accuracy | Macro-F1 | Confusion matrix (CONTRARY_TO / NOT_CONTRARY / SUPPORT) |
|---|---|---|---|
| ComplEx | 0.977 | 0.900 | CONTRARY_TO: 331/147/0 · NOT_CONTRARY: 59/8630/1 · SUPPORT: 0/7/75 |
| RotatE | 0.962 | 0.843 | CONTRARY_TO: 216/262/0 · NOT_CONTRARY: 92/8598/0 · SUPPORT: 0/0/82 |
| ConvKB | 0.963 | 0.848 | CONTRARY_TO: 239/239/0 · NOT_CONTRARY: 96/8594/0 · SUPPORT: 0/4/78 |

All three confuse CONTRARY_TO with NOT_CONTRARY far more than any other error — RotatE gets
*more* CONTRARY_TO triples wrong (262) than right (216). SUPPORT is essentially solved by all
three (structural: `tail_type == claim` alone nearly determines it). This is the accuracy/Macro-H@1
gap already visible in the ranking table — CONTRARY_TO recall is what separates ComplEx (best) from
the other two, not overall accuracy, which is dominated by the 93.9%-share NOT_CONTRARY class.

```bash
cd models
python kge_confusion_matrix.py
```

Saves `outputs/confusion_matrix_output/confusion_matrices.png` + `.json`.

### Comparison and Visualization

| File | Description |
|---|---|
| `models/compare_all_models.py` | Loads KGE CSVs + re-runs LR + loads GCN/GAT/GraphSAGE metrics + loads Takashima JSON; prints Tables 1 & 2; saves PNG + JSON |
| `models/visualize_results.py` | Reads `sup_experiment_results.xlsx`; produces per-model bar charts for KGE + LR |

`compare_all_models.py` looks for the Takashima R-GCN baseline JSON at (first match wins):
`../takashima-master-thesis-march-2026/data/training_results/exp_all_models_3class_fixed/experiment_results.json`,
falling back to `exp_all_models_3class_final/experiment_results.json` in either
`../takashima-master-thesis-march-2026/` or `../realearn-repo/takashima-master-thesis-march-2026/`.

## Project Structure

```
aba-mining-tasks-graph-embedding-kmitl-internship-2026/
├── data/
│   ├── input_data/
│   │   └── hotel_contrary_dataset_support.csv   ← main dataset (3 relations, 4 domains)
│   └── experiment_results/
│       └── sup_experiment_results.xlsx          ← auto-recorded experiment log
├── models/
│   ├── sup_rotate.py          ← RotatE training + evaluation
│   ├── sup_complex.py         ← ComplEx training + evaluation
│   ├── sup_distmult.py        ← DistMult training + evaluation
│   ├── sup_convkb.py          ← ConvKB training + evaluation
│   ├── sup_transe.py          ← TransE training + evaluation
│   ├── lr_baseline.py         ← LR on KGE embeddings (4 strategies)
│   ├── lr_onehot.py           ← LR on one-hot entity encoding
│   ├── graph_construction.py  ← Plain homogeneous ABA graph + shared split
│   ├── gnn_common.py          ← Shared GCN/GAT/GraphSAGE encoder + train/eval loop
│   ├── gcn.py                 ← GCN training + evaluation
│   ├── gat.py                 ← GAT training + evaluation
│   ├── graphsage.py           ← GraphSAGE training + evaluation
│   ├── graph_construction_hetero.py ← Typed (heterogeneous) ABA graph
│   ├── rgcn_common.py         ← R-GCN encoder + train/eval loop
│   ├── rgcn.py                ← R-GCN training + evaluation
│   ├── han_common.py          ← HAN encoder + train/eval loop (same typed graph as R-GCN)
│   ├── han.py                 ← HAN training + evaluation
│   ├── bert_node_features.py  ← Frozen BERT text embeddings for graph entities
│   ├── han_bert.py            ← HAN + BERT node features (whiteboard item 1)
│   ├── han_kfold.py           ← 5-fold confirmation: HAN vs HAN+BERT
│   ├── kge_confusion_matrix.py ← Confusion matrices for top-3 KGE models (no retrain)
│   ├── t5_multitask.py        ← Multi-task T5: attack-predict + relation-generate (text generation)
│   ├── caliensemble.py        ← Calibrated ensemble (all 5 KGE models)
│   ├── compare_all_models.py  ← Full comparison (KGE + LR + GNN + Takashima)
│   ├── visualize_results.py   ← Visualization from experiment Excel
│   └── testcases_sup.py       ← Unit test suite (458 tests)
└── outputs/
    ├── rotate_sup_output/        ← RotatE outputs
    ├── complex_sup_output/       ← ComplEx outputs
    ├── distmult_sup_output/      ← DistMult outputs
    ├── convkb_sup_output/        ← ConvKB outputs
    ├── transe_sup_output/        ← TransE outputs
    ├── onehot_sup_output/        ← OneHot-LR outputs
    ├── gcn_gnn_output/           ← GCN outputs
    ├── gat_gnn_output/           ← GAT outputs
    ├── graphsage_gnn_output/     ← GraphSAGE outputs
    ├── rgcn_gnn_output/          ← R-GCN (typed graph) outputs
    ├── han_gnn_output/           ← HAN (typed graph) outputs
    ├── hanbert_gnn_output/       ← HAN + BERT outputs
    ├── han_kfold_output/         ← 5-fold HAN vs HAN+BERT summary
    ├── confusion_matrix_output/  ← Top-3 KGE confusion matrices
    ├── t5multitask_output/       ← Multi-task T5 outputs
    ├── ensemble_output/          ← Ensemble results
    └── compare_all_models.png    ← 3×3 comparison figure (18 models)
```

## How to Run

### 1. Train a KGE model

```bash
cd models
python sup_rotate.py   # or sup_complex.py, sup_distmult.py, etc.
```

Requires a GPU for practical training times. Outputs are saved to `outputs/<model>_sup_output/`.

### 2. LR baseline

```bash
# Edit SOURCE_MODEL in lr_baseline.py first (e.g. "rotate")
python models/lr_baseline.py

# One-hot version (no GPU, no prior KGE run needed)
python models/lr_onehot.py
```

### 3. GNN baselines (plain, homogeneous graph)

```bash
cd models
python gcn.py         # or gat.py, graphsage.py
```

No GPU required (800-node graph, full-batch training, seconds per run).

### 4. R-GCN / HAN on the typed graph

```bash
cd models
python rgcn.py   # or han.py — same graph, attention-based encoder instead
```

### 4b. HAN + BERT / confusion matrices / k-fold confirmation

```bash
cd models
python han_bert.py             # HAN with frozen BERT node features instead of one-hot
python kge_confusion_matrix.py # confusion matrices for top-3 KGE models (no retrain)
python han_kfold.py            # 5-fold HAN vs HAN+BERT confirmation (~10 short runs)
```

### 5. Multi-task T5

```bash
cd models
python t5_multitask.py
```

Needs `transformers` + `sentencepiece` (see `requirements.txt`); downloads `t5-small` on first run.

### 6. Calibrated ensemble

All 5 KGE training scripts must have completed first (so all `.pkl` files exist):

```bash
python models/caliensemble.py
```

### 7. Full comparison plot

```bash
python models/compare_all_models.py
```

### 8. Run tests

```bash
cd models
python -m pytest testcases_sup.py -v
```

## Key Metrics

| Metric | Notes |
|---|---|
| **Macro-Hits@1** | Primary metric — per-relation accuracy averaged equally across 3 relations |
| **Micro-Hits@1** | Overall accuracy (dominated by NOT_CONTRARY at 93.9%) |
| **MRR** | Mean reciprocal rank across test triples |
| Hits@3, Hits@10 | Trivially 1.0 with only 3 relations — not informative |

The custom `RelationRankEvaluator` in each KGE script scores all 3 relations for every `(h, ?, t)` query and ranks the true relation — exactly mirroring the relation corruption training objective.
