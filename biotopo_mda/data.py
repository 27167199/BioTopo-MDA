"""Frozen inputs and train-only graph construction for the three datasets.

The files under ``data`` are the inputs used for the reported runs:

- ``{dataset}_graph.pt``      hetero graph with the released / adapted node
  features and all auxiliary relations; the target relation is left empty.
- ``{dataset}_fold{f}.npz``   train/val/test pairs and labels of one frozen
  split (MiDrug: fold 0; MDR/MDS: folds 0-4).

At run time only the target relation is (re)installed with the shared training
positives.  Validation and test positives never enter the message graph, and
the validation AUC is the only model-selection signal.
"""
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATASETS = ("MiDrug", "MDR", "MDS")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def split_path(dataset, fold):
    return DATA_DIR / f"{dataset}_fold{fold}.npz"


def load_fold(dataset, fold):
    """Train/val/test pairs (N, 2) and labels (N,) of one frozen split."""
    with np.load(split_path(dataset, fold)) as z:
        return {k: z[k] for k in z.files}


def load_split(path):
    """Same as ``load_fold`` for an explicit split file (e.g. a cold split)."""
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def load_graph(dataset):
    return torch.load(DATA_DIR / f"{dataset}_graph.pt", map_location="cpu")


def build_graph(data, dataset):
    """Frozen graph with the shared training positives as the only target edges."""
    graph = load_graph(dataset)
    positive = data["train_pairs"][data["train_y"] == 1]
    edges = torch.as_tensor(positive.T.copy(), dtype=torch.long)
    graph["miRNA", "MiDrug", "drug"].edge_index = edges
    graph["drug", "rev_MiDrug", "miRNA"].edge_index = edges.flip(0)
    return graph


@dataclass
class Structure:
    xr: torch.Tensor
    xd: torch.Tensor
    xk: torch.Tensor
    n_mir: int
    n_drug: int
    Sr: torch.Tensor
    Sd: torch.Tensor
    Sr1: torch.Tensor
    Sd1: torch.Tensor
    A_ml: torch.Tensor = None   # miRNA x lncRNA adjacency (graphs with lncRNA)
    A_ld: torch.Tensor = None   # lncRNA x drug adjacency (graphs with lncRNA)


def structure_data(graph):
    """Dense same-type relation operators of the message graph.

    ``Sr1``/``Sd1`` keep the released self-loop multiplicity (needed by the
    exact QMP correction); ``Sr``/``Sd`` are the zero-diagonal channels used by
    the SP-RNCN content and MC-EASE statistics.
    """
    def adjacency(edge):
        idx = graph[edge].edge_index
        out = torch.zeros(graph[edge[0]].num_nodes, graph[edge[2]].num_nodes, device=idx.device)
        out.index_put_((idx[0], idx[1]), torch.ones(idx.shape[1], device=idx.device), accumulate=True)
        return out

    sr1 = adjacency(("miRNA", "MiMi", "miRNA"))
    sd1 = adjacency(("drug", "DrugDrug", "drug"))
    sr, sd = sr1.clone(), sd1.clone()
    sr.fill_diagonal_(0)
    sd.fill_diagonal_(0)
    has_lnc = "lncRNA" in graph.node_types
    a_ml = adjacency(("miRNA", "rev_LncMi", "lncRNA")) if has_lnc else None
    a_ld = adjacency(("lncRNA", "LncDrug", "drug")) if has_lnc else None
    return Structure(xr=graph["miRNA"].x, xd=graph["drug"].x, xk=graph["miRNA"].x,
                     n_mir=graph["miRNA"].num_nodes, n_drug=graph["drug"].num_nodes,
                     Sr=sr, Sd=sd, Sr1=sr1, Sd1=sd1, A_ml=a_ml, A_ld=a_ld)
