"""
Multi-task T5 for ABA relation prediction, reformulated as text generation —
implements the whiteboard sketch: "4. multi-task learning / 4.1 Preprocess
each edge's type to be 'string generation'" with the "attack-predict" -> T5
-> "yes" / (e,r,e) diagram.

Every edge (head, relation, tail) is turned into TWO text-generation
examples that share one T5 encoder-decoder, distinguished only by a prompt
prefix (T5's native multi-task format):

  Task "attack-predict"   — head/tail text -> "yes" / "no"
      (coarse: is this an attack edge, i.e. relation == CONTRARY_TO?)
  Task "relation-generate" — head/tail text -> "CONTRARY_TO" / "NOT_CONTRARY"
      / "SUPPORT"  (the 3-way label every other model in this repo predicts,
      here generated as a string instead of a softmax class index)

Training both tasks together on one model is the "multi-task learning" the
whiteboard asks for: attack-predict is a coarser view of the same signal
relation-generate needs, so it acts as an auxiliary task for the harder
3-way generation.

Reuses the identical stratified train/val/test split (graph_construction.py)
as every other model in this repo, so results are comparable. Early
stopping selects on val relation-generate macro-F1, since that 3-way task
is the primary target (attack-predict is auxiliary).

Claude-Assisted
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from transformers import T5ForConditionalGeneration, T5TokenizerFast

from graph_construction import CSV_PATH, RELATIONS, stratified_split

ROOT = Path(__file__).resolve().parent.parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_ID = "t5-small"
ATTACK_PREFIX = "attack-predict"
RELATION_PREFIX = "relation-generate"
ATTACK_LABELS = ["yes", "no"]
MAX_INPUT_LEN = 64
MAX_TARGET_LEN = 8


def _readable(entity: str) -> str:
    """'no_evident_not_good_check-out_time' -> 'no evident not good check-out
    time' — T5 was pretrained on natural text, so this is closer to its
    pretraining distribution than the raw underscored entity id."""
    return str(entity).replace("_", " ")


def build_examples(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (triple, task) — the 'preprocess each edge's type to be
    string generation' step: instead of a class index, every edge becomes
    an (input_text, target_text) pair for each of the two tasks."""
    rows = []
    for _, r in df.iterrows():
        head, tail, rel = _readable(r["head"]), _readable(r["tail"]), r["relation"]
        rows.append({
            "task": "attack", "head": r["head"], "tail": r["tail"], "relation": rel,
            "input_text": f"{ATTACK_PREFIX}: head: {head} tail: {tail}",
            "target_text": "yes" if rel == "CONTRARY_TO" else "no",
        })
        rows.append({
            "task": "relation", "head": r["head"], "tail": r["tail"], "relation": rel,
            "input_text": f"{RELATION_PREFIX}: head: {head} tail: {tail}",
            "target_text": rel,
        })
    return pd.DataFrame(rows)


class T5TextPairDataset(Dataset):
    def __init__(self, examples: pd.DataFrame, tokenizer):
        self.inputs = tokenizer(
            examples["input_text"].tolist(), max_length=MAX_INPUT_LEN,
            truncation=True, padding="max_length", return_tensors="pt",
        )
        targets = tokenizer(
            examples["target_text"].tolist(), max_length=MAX_TARGET_LEN,
            truncation=True, padding="max_length", return_tensors="pt",
        )
        labels = targets["input_ids"].clone()
        labels[labels == tokenizer.pad_token_id] = -100  # ignore pad in loss
        self.labels = labels

    def __len__(self):
        return self.inputs["input_ids"].shape[0]

    def __getitem__(self, idx):
        return {
            "input_ids": self.inputs["input_ids"][idx],
            "attention_mask": self.inputs["attention_mask"][idx],
            "labels": self.labels[idx],
        }


@torch.no_grad()
def generate_predictions(model, tokenizer, examples: pd.DataFrame, batch_size=64):
    model.eval()
    preds = []
    texts = examples["input_text"].tolist()
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        enc = tokenizer(batch, max_length=MAX_INPUT_LEN, truncation=True,
                         padding=True, return_tensors="pt").to(DEVICE)
        out = model.generate(**enc, max_new_tokens=MAX_TARGET_LEN)
        preds.extend(tokenizer.batch_decode(out, skip_special_tokens=True))
    return [p.strip() for p in preds]


def evaluate_task(examples: pd.DataFrame, preds, labels):
    """labels: ordered list of valid target strings for this task — anything
    else the model generates (a malformed string) is scored as wrong via the
    '<invalid>' bucket rather than crashing the metric computation."""
    y_true = examples["target_text"].tolist()
    y_pred = [p if p in labels else "<invalid>" for p in preds]
    acc = accuracy_score(y_true, y_pred)
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    invalid = sum(1 for pp in preds if pp not in labels)
    metrics = {
        "Accuracy": float(acc), "Precision": float(p), "Recall": float(r), "F1": float(f),
        "invalid_generations": int(invalid),
    }
    return metrics, cm


def train_and_evaluate(model_name="T5MultiTask", model_id=MODEL_ID,
                        lr=3e-4, batch_size=16, max_epochs=15, patience=3,
                        min_epochs=2, seed=42, train_df=None, val_df=None, test_df=None):
    torch.manual_seed(seed)
    np.random.seed(seed)

    print("=" * 60)
    print(f"Training {model_name} ({model_id}) — multi-task text generation")
    print("=" * 60)

    if train_df is None:
        df = (pd.read_csv(CSV_PATH)
                .drop_duplicates(subset=["head", "relation", "tail"])
                .reset_index(drop=True))
        train_df, val_df, test_df = stratified_split(df)
    print(f"Triples — train: {len(train_df):,}  val: {len(val_df):,}  test: {len(test_df):,}")

    ex_train = build_examples(train_df)
    ex_val = build_examples(val_df)
    print(f"Text-generation examples (2 tasks/triple) — train: {len(ex_train):,}  val: {len(ex_val):,}")

    tokenizer = T5TokenizerFast.from_pretrained(model_id)
    model = T5ForConditionalGeneration.from_pretrained(model_id).to(DEVICE)

    train_ds = T5TextPairDataset(ex_train, tokenizer)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    ex_val_attack = ex_val[ex_val["task"] == "attack"].reset_index(drop=True)
    ex_val_relation = ex_val[ex_val["task"] == "relation"].reset_index(drop=True)

    best_val_f1 = -1.0
    best_state = None
    best_epoch = 0
    patience_left = patience

    start_time = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        epoch_loss = 0.0
        for batch in train_loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            optimizer.zero_grad()
            out = model(**batch)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += out.loss.item()
        epoch_loss /= len(train_loader)

        val_preds_rel = generate_predictions(model, tokenizer, ex_val_relation)
        val_metrics_rel, _ = evaluate_task(ex_val_relation, val_preds_rel, RELATIONS)
        val_preds_atk = generate_predictions(model, tokenizer, ex_val_attack)
        val_metrics_atk, _ = evaluate_task(ex_val_attack, val_preds_atk, ATTACK_LABELS)

        print(f"  Epoch {epoch:3d}  loss={epoch_loss:.4f}  "
              f"val_relation_acc={val_metrics_rel['Accuracy']:.4f} F1={val_metrics_rel['F1']:.4f}  "
              f"val_attack_acc={val_metrics_atk['Accuracy']:.4f} F1={val_metrics_atk['F1']:.4f}")

        val_f1 = val_metrics_rel["F1"]  # 3-way relation task is the primary target
        if val_f1 > best_val_f1 + 1e-4:
            best_val_f1 = val_f1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            patience_left = patience
        elif epoch >= min_epochs:
            patience_left -= 1
            if patience_left <= 0:
                print(f"  Early stopping at epoch {epoch} (best epoch {best_epoch}, "
                      f"best val relation macro-F1 {best_val_f1:.4f})")
                break

    elapsed = time.time() - start_time
    if best_state is not None:
        model.load_state_dict(best_state)

    ex_test = build_examples(test_df)
    ex_test_attack = ex_test[ex_test["task"] == "attack"].reset_index(drop=True)
    ex_test_relation = ex_test[ex_test["task"] == "relation"].reset_index(drop=True)

    test_preds_rel = generate_predictions(model, tokenizer, ex_test_relation)
    test_metrics_rel, cm_rel = evaluate_task(ex_test_relation, test_preds_rel, RELATIONS)
    test_preds_atk = generate_predictions(model, tokenizer, ex_test_attack)
    test_metrics_atk, cm_atk = evaluate_task(ex_test_attack, test_preds_atk, ATTACK_LABELS)

    print("\n" + "=" * 60)
    print(f"{model_name} — Test results (best epoch {best_epoch}, {elapsed:.1f}s)")
    print("=" * 60)
    print("Task 1 — relation-generate (3-way, primary):")
    for k, v in test_metrics_rel.items():
        print(f"  {k:<20}: {v}")
    print("\n  Confusion matrix (rows=Actual, cols=Predicted):")
    print("  " + f"{'':>14}" + "".join(f"{r:>14}" for r in RELATIONS))
    for i, rel in enumerate(RELATIONS):
        print("  " + f"{rel:>14}" + "".join(f"{cm_rel[i][j]:>14}" for j in range(len(RELATIONS))))

    print("\nTask 2 — attack-predict (binary, auxiliary):")
    for k, v in test_metrics_atk.items():
        print(f"  {k:<20}: {v}")

    _save_outputs(model_name, ex_test_relation, test_preds_rel, cm_rel, test_metrics_rel,
                  ex_test_attack, test_preds_atk, cm_atk, test_metrics_atk,
                  best_epoch, elapsed)
    return test_metrics_rel, test_metrics_atk


def _save_outputs(model_name, ex_test_relation, preds_rel, cm_rel, metrics_rel,
                   ex_test_attack, preds_atk, cm_atk, metrics_atk, best_epoch, elapsed):
    out_dir = ROOT / "outputs" / f"{model_name.lower()}_output"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_pred_rel = ex_test_relation.copy()
    df_pred_rel["predicted"] = preds_rel
    df_pred_rel["correct"] = df_pred_rel["predicted"] == df_pred_rel["target_text"]
    df_pred_rel.to_csv(out_dir / "test_predictions_relation.csv", index=False)

    df_pred_atk = ex_test_attack.copy()
    df_pred_atk["predicted"] = preds_atk
    df_pred_atk["correct"] = df_pred_atk["predicted"] == df_pred_atk["target_text"]
    df_pred_atk.to_csv(out_dir / "test_predictions_attack.csv", index=False)

    payload = {
        "model": model_name, "base_model": MODEL_ID,
        "best_epoch": best_epoch, "training_time_sec": round(elapsed, 2),
        "metrics_relation_generate": metrics_rel,
        "metrics_attack_predict": metrics_atk,
        "confusion_matrix_relation": {"labels": RELATIONS, "matrix": cm_rel.tolist()},
        "confusion_matrix_attack": {"labels": ATTACK_LABELS, "matrix": cm_atk.tolist()},
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\nSaved: {out_dir}/test_predictions_relation.csv")
    print(f"Saved: {out_dir}/test_predictions_attack.csv")
    print(f"Saved: {out_dir}/metrics.json")


if __name__ == "__main__":
    train_and_evaluate()
