"""Fixed configuration of BioTopo-MDA.

Every field defaults to the released recipe; the optional fields select the
experimental variants (fusion head, channel normalisation, metapath channel,
FSC-MAE pretraining).
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    hidden: int = 256
    layers: int = 2
    ncn_dim: int = 64
    ncn_rels: tuple = ("co", "knn", "dknn")
    ease_lambdas: tuple = (10.0, 50.0)
    fusion: str = "concat"
    ease_norm: str = "bn"
    metapath: str = "none"
    mae: str = "none"
    mae_transfer: str = "legacy"
    mae_blend: float = 1.0
    ablate: str = ""
    biobridge: str = "none"
    pair_mod: str = "none"
    bias_sep: bool = False
    bias_deg_only: bool = False
    grl_weight: float = 0.0
    nongnn_het: bool = False
    nongnn_topo_only: bool = False
