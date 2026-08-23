"""
Confusion-matrix analysis for the top-3 KGE performers by Macro-H@1
(ComplEx, RotatE, ConvKB — see compare_all_models.py / README) — whiteboard
item 3 ("Analyze using confusion matrix", sk-learn sketch: rows = Actual,
cols = Predicted).

Loads the already-trained model + TriplesFactory pickles each sup_<model>.py
run saved (trained_model_<Model>.pkl / triples_factory_<Model>.pkl) — no
retraining. relation_eval_ranked.csv only stores the *rank of the true
relation* under filtered evaluation, never what the model would actually
predict without being told the answer, so it can't build a confusion matrix
by itself: this script re-scores every test triple's 3 candidate relations
with score_hrt() and takes the argmax (unfiltered — filtering the known
true relation out, as the ranking metric does, would leak the answer into
what's supposed to be a genuine prediction) as the predicted label.

Claude-Assisted
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pickle
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

from graph_construction import RELATIONS

ROOT = Path(__file__).resolve().parent.parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = ROOT / "outputs" / "confusion_matrix_output"

TOP3 = {
    "ComplEx": "complex_sup_output",
    "RotatE": "rotate_sup_output",
    "ConvKB": "convkb_sup_output",
}


def predict_relations(model_name: str, folder: str, batch_size: int = 2048):
    out_dir = ROOT / "outputs" / folder
    with open(out_dir / f"trained_model_{model_name}.pkl", "rb") as f:
        model = pickle.load(f)
    with open(out_dir / f"triples_factory_{model_name}.pkl", "rb") as f:
        training = pickle.load(f)
    model = model.to(DEVICE)
    model.eval()

    entity_to_id = training.entity_to_id
    relation_to_id = training.relation_to_id
    real_rel_names = [r for r in RELATIONS if r in relation_to_id]
    real_rel_ids = [relation_to_id[r] for r in real_rel_names]

    df_test = pd.read_csv(out_dir / "test_triples.csv")
    h_ids = torch.tensor(df_test["head"].map(entity_to_id).to_numpy(), dtype=torch.long, device=DEVICE)
    t_ids = torch.tensor(df_test["tail"].map(entity_to_id).to_numpy(), dtype=torch.long, device=DEVICE)
    n = len(df_test)

    all_scores = torch.zeros(n, len(real_rel_ids), device=DEVICE)
    with torch.no_grad():
        for ri, rel_id in enumerate(real_rel_ids):
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                h_b, t_b = h_ids[start:end], t_ids[start:end]
                r_b = torch.full((end - start,), rel_id, dtype=torch.long, device=DEVICE)
                hrt = torch.stack([h_b, r_b, t_b], dim=1)
                all_scores[start:end, ri] = model.score_hrt(hrt).squeeze(-1)

    pred_idx = all_scores.argmax(dim=1).cpu().numpy()
    y_pred = [real_rel_names[i] for i in pred_idx]
    y_true = df_test["relation"].tolist()
    return y_true, y_pred


def analyze_all():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = {}

    fig, axes = plt.subplots(1, len(TOP3), figsize=(5.2 * len(TOP3), 4.6))
    if len(TOP3) == 1:
        axes = [axes]

    for ax, (model_name, folder) in zip(axes, TOP3.items()):
        y_true, y_pred = predict_relations(model_name, folder)
        cm = confusion_matrix(y_true, y_pred, labels=RELATIONS)
        report = classification_report(y_true, y_pred, labels=RELATIONS,
                                        output_dict=True, zero_division=0)
        acc = float((np.array(y_true) == np.array(y_pred)).mean())

        print("=" * 60)
        print(f"{model_name} — test confusion matrix (rows=Actual, cols=Predicted)")
        print("=" * 60)
        print(f"{'':>14}" + "".join(f"{r:>14}" for r in RELATIONS))
        for i, r in enumerate(RELATIONS):
            print(f"{r:>14}" + "".join(f"{cm[i][j]:>14}" for j in range(len(RELATIONS))))
        print(f"Accuracy: {acc:.4f}  Macro-F1: {report['macro avg']['f1-score']:.4f}")
        print()

        results[model_name] = {
            "labels": RELATIONS,
            "confusion_matrix": cm.tolist(),
            "accuracy": acc,
            "classification_report": report,
        }

        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{model_name}\nAcc={acc:.3f}  Macro-F1={report['macro avg']['f1-score']:.3f}",
                      fontsize=10)
        ax.set_xticks(range(len(RELATIONS)))
        ax.set_yticks(range(len(RELATIONS)))
        ax.set_xticklabels(RELATIONS, rotation=30, ha="right", fontsize=8)
        ax.set_yticklabels(RELATIONS, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        vmax = cm.max()
        for i in range(len(RELATIONS)):
            for j in range(len(RELATIONS)):
                color = "white" if cm[i, j] > vmax * 0.6 else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=9, color=color)

    fig.suptitle("Confusion Matrices — Top-3 KGE Models (by Macro-H@1)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    png_path = OUT_DIR / "confusion_matrices.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {png_path}")

    json_path = OUT_DIR / "confusion_matrices.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved: {json_path}")

    return results


if __name__ == "__main__":
    analyze_all()
