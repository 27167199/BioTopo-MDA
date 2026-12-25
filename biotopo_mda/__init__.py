"""BioTopo-MDA: decoupled topological, collaborative and biological fusion for
miRNA-drug association prediction.

SP-RNCN  pooled intermediate-node states along query-excluded simple paths
MC-EASE  masked-cell EASE collaborative scores (lambda = 10, 50, both sides)
BioBridge  mechanistic coupling and zero-diagonal bidirectional diffusion
"""
from .config import ModelConfig

MODEL_NAME = "BioTopo-MDA"

__all__ = ["ModelConfig", "MODEL_NAME"]
