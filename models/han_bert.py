"""
HAN + BERT — whiteboard item 1. Identical typed graph, edges, split,
classifier head, training loop and metrics as han.py; the only difference
is node_features: frozen BERT text embeddings (bert_node_features.py)
instead of one-hot. This is the one ingredient the README already flagged
as separating plain HAN (F1 0.772) from Takashima's BERT-RGCN baseline
(F1 0.857) — see graph_construction_hetero.py's node_features comment.

Claude-Assisted
"""
from bert_node_features import attach_bert_features
from graph_construction_hetero import ABAHeteroGraph
from han_common import train_and_evaluate

if __name__ == "__main__":
    graph = ABAHeteroGraph()
    attach_bert_features(graph)
    train_and_evaluate(model_name="HANBert", graph=graph)
