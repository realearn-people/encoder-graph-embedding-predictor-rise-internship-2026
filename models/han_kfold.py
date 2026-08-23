"""
K-fold confirmation for the HAN vs HAN+BERT comparison — the professor's
"What's Next" slide, step 02: resting the HAN+BERT vs plain-HAN comparison
on a single train/val/test split risks the "improvement" being a split
artifact rather than a real gain, so this reruns both variants across k
stratified folds and reports mean +/- std test Accuracy / F1 / AUC.

Each fold: (k-1)/k of the data is train+val (further split 90/10 for early
stopping), 1/k is held out as test — stratified by relation label so every
fold sees all 3 classes at roughly the dataset's overall ratio. The graph
structure (entities, edges, node/edge types) is built once from the full
dataset per han_common.py's existing (transductive) convention — only which
triples supervise train/val/test changes across folds, exactly mirroring
the single-split scripts' methodology.

Claude-Assisted
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from bert_node_features import attach_bert_features
from graph_construction import CSV_PATH
from graph_construction_hetero import ABAHeteroGraph
from han_common import train_and_evaluate

ROOT = Path(__file__).resolve().parent.parent
K = 5
SEED = 42


def _build_graph_for_fold(df_all, train_idx, test_idx, use_bert, seed):
    graph = ABAHeteroGraph()  # full-dataset entity vocab / edges / node types
    fold_train_val = df_all.iloc[train_idx].reset_index(drop=True)
    graph.df_test = df_all.iloc[test_idx].reset_index(drop=True)
    graph.df_train, graph.df_val = train_test_split(
        fold_train_val, test_size=0.1, random_state=seed,
        stratify=fold_train_val["relation"],
    )
    graph.df_train = graph.df_train.reset_index(drop=True)
    graph.df_val = graph.df_val.reset_index(drop=True)
    if use_bert:
        attach_bert_features(graph)
    return graph


def run_kfold(k=K, seed=SEED, max_epochs=150, patience=20, min_epochs=10):
    df = (pd.read_csv(CSV_PATH)
            .drop_duplicates(subset=["head", "relation", "tail"])
            .reset_index(drop=True))

    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    results = {"HAN": [], "HANBert": []}

    for fold, (train_idx, test_idx) in enumerate(skf.split(df, df["relation"]), start=1):
        print("\n" + "#" * 70)
        print(f"# FOLD {fold}/{k}")
        print("#" * 70)

        for variant, use_bert in [("HAN", False), ("HANBert", True)]:
            graph = _build_graph_for_fold(df, train_idx, test_idx, use_bert, seed)
            metrics = train_and_evaluate(
                model_name=f"{variant}_fold{fold}", graph=graph,
                max_epochs=max_epochs, patience=patience, min_epochs=min_epochs, seed=seed,
            )
            results[variant].append(metrics)

    print("\n" + "=" * 70)
    print(f"K-FOLD SUMMARY (k={k})")
    print("=" * 70)
    summary = {}
    for variant, runs in results.items():
        acc = np.array([r["Accuracy"] for r in runs])
        f1 = np.array([r["F1"] for r in runs])
        auc = np.array([r["AUC"] for r in runs])
        summary[variant] = {
            "Accuracy_mean": float(acc.mean()), "Accuracy_std": float(acc.std()),
            "F1_mean": float(f1.mean()), "F1_std": float(f1.std()),
            "AUC_mean": float(auc.mean()), "AUC_std": float(auc.std()),
            "per_fold": runs,
        }
        print(f"{variant:<10}  Acc={acc.mean():.4f}+/-{acc.std():.4f}  "
              f"F1={f1.mean():.4f}+/-{f1.std():.4f}  AUC={auc.mean():.4f}+/-{auc.std():.4f}")

    out_dir = ROOT / "outputs" / "han_kfold_output"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "kfold_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved: {out_dir}/kfold_summary.json")
    return summary


if __name__ == "__main__":
    run_kfold()
