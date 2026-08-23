"""
Frozen BERT text features for ABA graph nodes — the "BERT" half of
whiteboard item 1 ("HAN + BERT"). Same recipe Takashima's BERT-RGCN
baseline uses (embed_node.py): mean-pool bert-base-uncased's
last_hidden_state over the entity's (readable) name, frozen, no
fine-tuning. This replaces the one-hot node features every plain
GCN/GAT/GraphSAGE/R-GCN/HAN model in this repo uses so far — one-hot
carries zero information about what an entity *means*, BERT does.

Cached to disk since recomputing ~800 entities' embeddings is quick but
re-running BERT on every training run is unnecessary.

Claude-Assisted
"""
import pickle
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
CACHE_PATH = ROOT / "outputs" / "bert_node_embeddings.pkl"
MODEL_NAME = "google-bert/bert-base-uncased"


def _readable(entity: str) -> str:
    """'no_evident_not_good_check-out_time' -> 'no evident not good
    check-out time' — closer to BERT's pretraining text distribution than
    the raw underscored entity id."""
    return str(entity).replace("_", " ")


@torch.no_grad()
def compute_bert_embeddings(entity_names, device=None, batch_size=32):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()

    texts = [_readable(e) for e in entity_names]
    chunks = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True,
                            truncation=True, max_length=32).to(device)
        out = model(**inputs)
        chunks.append(out.last_hidden_state.mean(dim=1).cpu())  # mean pool over tokens
    return torch.cat(chunks, dim=0)


def attach_bert_features(graph, use_cache=True):
    """Replace graph.node_features (one-hot) with frozen BERT text
    embeddings, in the entity-id order graph already uses — edges, split,
    and classifier head are all untouched, so this is a pure feature swap."""
    entity_names = [graph.id_to_entity[i] for i in range(graph.num_nodes)]

    if use_cache and CACHE_PATH.exists():
        with open(CACHE_PATH, "rb") as f:
            cached = pickle.load(f)
        if cached["entities"] == entity_names:
            graph.node_features = cached["embeddings"]
            return graph

    print(f"Computing BERT embeddings for {len(entity_names)} entities ({MODEL_NAME})...")
    emb = compute_bert_embeddings(entity_names)
    graph.node_features = emb

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE_PATH, "wb") as f:
        pickle.dump({"entities": entity_names, "embeddings": emb}, f)
    print(f"Saved: {CACHE_PATH}")
    return graph


if __name__ == "__main__":
    from graph_construction_hetero import ABAHeteroGraph

    graph = ABAHeteroGraph()
    attach_bert_features(graph, use_cache=False)
    print(f"node_features shape: {tuple(graph.node_features.shape)}")
