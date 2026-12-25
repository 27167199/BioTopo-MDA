#!/usr/bin/env python
"""Lightweight release check: hashes, model assembly and one finite forward pass."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from biotopo_mda.adapter import Adapter
from biotopo_mda.config import ModelConfig
from biotopo_mda.data import build_graph, load_fold


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_hashes():
    sums = HERE / "data" / "SHA256SUMS"
    for line in sums.read_text().splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(None, 1)
        path = HERE / rel.strip()
        assert path.exists(), path
        assert sha256(path) == digest, f"Data hash mismatch: {rel}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    check_hashes()
    device = torch.device(args.device)
    data = load_fold("MDS", 0)
    graph = build_graph(data, "MDS")
    cfg = ModelConfig(hidden=256, ablate="qmp,qis", biobridge="res",
                      fusion="concat", ease_norm="bn")
    adapter = Adapter(data, graph, device, cfg=cfg, loss="bce", qis_norm="z",
                      target_dropout=0.0, dataset="MDS", bio_boost=False)
    model = adapter.model
    assert model.m1 is False and model.qmp_on is False
    assert model.sp_on and model.ease_on and not model.qis_on and model.bio_res_on
    assert adapter.bb.dim == 16
    assert model.lin1.in_features == 1024
    model.eval()
    with torch.no_grad():
        pairs = torch.as_tensor(data["test_pairs"][:256].T.copy(), dtype=torch.long, device=device)
        r, d = pairs
        qis = adapter.qn(adapter.ps.qis(r, d))
        ease = adapter.ps.ease(r, d)
        bio = adapter.bio_norm_obj(adapter.bb(r, d))
        logits = model(pairs, adapter.ps, qis, ease, adapter.dense, bio=bio)
    assert logits.shape == (256,) and torch.isfinite(logits).all()
    print(f"OK: {len(data['test_pairs'])} test pairs; BioBridge={adapter.bb.dim}-D; "
          f"main head input={model.lin1.in_features}; forward finite.")


if __name__ == "__main__":
    main()
