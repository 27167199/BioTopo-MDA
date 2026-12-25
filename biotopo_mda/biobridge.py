"""Query-edge-free Bidirectional Biological Mechanism Bridge (BioBridge) channel for BioTopo-MDA.

Strictly QMP-free and mathematically query-edge-invariant:
  1. Direct Mechanistic Gene & Pathway Coupling (4-D summary, ZERO miRNA-drug labels):
     - Drug direct targets (DrugCentral + DGIdb) <-> miRNA targets (miRTarBase, TargetScan)
     - Drug LINCS L1000 Up/Down perturbation signatures <-> miRNA targets (miRTarBase, TargetScan)
     - Drug DSigDB signatures <-> miRNA miRTarBase targets
     - Drug unified Reactome/KEGG pathways <-> miRNA Reactome/KEGG pathways
  2. Zero-Diagonal Bidirectional Biological Kernel Diffusion (12-D, strictly on train A):
     - miRNA-side: RNA-FM, miRTarBase, TargetScan, miRNA-Pathways, exact LOO biological Kernel Ridge
     - Drug-side: ChemBERTa-768/2, direct targets, LINCS L1000, pathways, ATC/Pharm/ChEBI, exact LOO Kernel Ridge
     - Bilinear 2-sided diffusion: Sm_bio_0 @ A @ Sd_bio_0^T
     Because every similarity / LOO-hat operator has EXACT zero diagonal, the channel value for
     query (r, d) mathematically NEVER accesses A[r, d] (zero target-edge leakage without QMP!).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
import torch

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PRIOR_DIR = Path(os.environ.get("BIOTOPO_MDA_BIOBRIDGE_DIR", DATA_DIR / "biobridge"))
ENT_DIR = Path(os.environ.get("BIOTOPO_MDA_ENTITY_DIR", DATA_DIR / "entities"))
BIDIR_PATH = PRIOR_DIR / "bidirectional_bio_priors.json"
DRUG_ENRICHED_PATH = PRIOR_DIR / "external_drug_priors_enriched.json"

_CACHE: dict[tuple[str, str, int], dict[str, np.ndarray]] = {}


def _l2_norm(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


def _expand_atc(codes: list[str]) -> list[str]:
    toks = set()
    for c in codes:
        c = str(c).strip().upper()
        for k, lvl in ((1, "L1"), (3, "L2"), (4, "L3"), (5, "L4"), (7, "L5")):
            if len(c) >= k:
                toks.add(f"{lvl}:{c[:k]}")
    return sorted(toks)


def _tfidf_self_sim(sets_list: list[list[str]]) -> np.ndarray:
    vocab: dict[str, int] = {}
    df: dict[int, int] = {}
    for s in sets_list:
        for tok in set(s):
            idx = vocab.setdefault(tok, len(vocab))
            df[idx] = df.get(idx, 0) + 1
    V = len(vocab)
    n = len(sets_list)
    if V == 0:
        return np.zeros((n, n), dtype=np.float64)
    idf = np.array([math.log((n + 1.0) / (df[i] + 1.0)) + 1.0 for i in range(V)], dtype=np.float64)
    rows, cols, vals = [], [], []
    for r, s in enumerate(sets_list):
        for tok in set(s):
            c = vocab[tok]
            rows.append(r); cols.append(c); vals.append(idf[c])
    M = csr_matrix((vals, (rows, cols)), shape=(n, V), dtype=np.float64)
    norms = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel()) + 1e-8
    M = M.multiply(1.0 / norms[:, None])
    return (M @ M.T).toarray()


def _shared_tfidf_pair(drug_sets: list[list[str]], mirna_sets: list[list[str]]):
    vocab: dict[str, int] = {}
    df: dict[int, int] = {}
    for s in drug_sets:
        for tok in set(s):
            idx = vocab.setdefault(tok, len(vocab))
            df[idx] = df.get(idx, 0) + 1
    for s in mirna_sets:
        for tok in set(s):
            idx = vocab.setdefault(tok, len(vocab))
            df[idx] = df.get(idx, 0) + 1
    V = len(vocab)
    nd, nm = len(drug_sets), len(mirna_sets)
    if V == 0:
        z = np.zeros((nm, nd), dtype=np.float64)
        return z, z, np.zeros((nd, nd)), np.zeros((nm, nm))
    N_tot = nd + nm
    idf = np.array([math.log((N_tot + 1.0) / (df[i] + 1.0)) + 1.0 for i in range(V)], dtype=np.float64)

    def _csr(sets_list, use_idf=True):
        rows, cols, vals = [], [], []
        for r, s in enumerate(sets_list):
            for tok in set(s):
                c = vocab[tok]
                rows.append(r); cols.append(c); vals.append(idf[c] if use_idf else 1.0)
        M = csr_matrix((vals, (rows, cols)), shape=(len(sets_list), V), dtype=np.float64)
        if use_idf:
            norms = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel()) + 1e-8
            M = M.multiply(1.0 / norms[:, None])
        return M

    D_t = _csr(drug_sets, True)
    M_t = _csr(mirna_sets, True)
    cos_mat = (M_t @ D_t.T).toarray()

    D_b = _csr(drug_sets, False)
    M_b = _csr(mirna_sets, False)
    ov_mat = np.log1p((M_b @ D_b.T).toarray())

    S_d = (D_t @ D_t.T).toarray()
    S_m = (M_t @ M_t.T).toarray()
    return cos_mat, ov_mat, S_d, S_m


def _zero_diag_row_norm(S: np.ndarray) -> np.ndarray:
    S0 = np.clip(S.copy(), 0.0, None)
    np.fill_diagonal(S0, 0.0)
    return S0 / (S0.sum(axis=1, keepdims=True) + 1e-8)


def _loo_kernel_hat_gpu(S_np: np.ndarray, lam: float, device: torch.device) -> torch.Tensor:
    """Exact leave-one-out Kernel Ridge hat operator on GPU with STRICT zero diagonal.

    For any A, (H_loo @ A)[i, j] = sum_{k != i} H_loo[i, k] * A[k, j] NEVER touches A[i, j]!
    """
    S = torch.from_numpy(S_np).to(device=device, dtype=torch.float32)
    n = S.shape[0]
    eye = torch.eye(n, device=device, dtype=torch.float32)
    H = S @ torch.linalg.inv(S + lam * eye)
    h_diag = torch.clamp(torch.diagonal(H), 0.0, 0.95)
    H_loo = H.clone()
    H_loo.fill_diagonal_(0.0)
    H_loo = H_loo / (1.0 - h_diag).unsqueeze(1)
    return H_loo


def _load_entity_operators(dataset: str, xd_graph: np.ndarray, mode: str, shuffle_seed: int) -> dict[str, np.ndarray]:
    key = (dataset, mode, shuffle_seed if mode == "shuffled" else 0)
    if key in _CACHE:
        return _CACHE[key]

    disk_cache = PRIOR_DIR / f"biobridge_ops_{dataset}.npz"
    if disk_cache.exists():
        z = np.load(disk_cache, allow_pickle=False)
        ops = {k: z[k] for k in z.files}
        nm, nd = ops["Sm_bio"].shape[0], ops["Sd_bio"].shape[0]
    else:
        required = (BIDIR_PATH, DRUG_ENRICHED_PATH, ENT_DIR / f"{dataset}_entities.json",
                    ENT_DIR / f"{dataset}_plmf_cache.pt")
        if not all(path.exists() for path in required):
            raise FileNotFoundError(
                f"BioBridge operator cache not found: {disk_cache}. "
                "The release bundles precomputed biobridge_ops_<dataset>.npz under data/biobridge; "
                "set BIOTOPO_MDA_BIOBRIDGE_DIR to that directory or provide the raw biological-prior "
                "assets and set BIOTOPO_MDA_ENTITY_DIR."
            )
        bidir = json.loads(BIDIR_PATH.read_text())[dataset]
        drug_enr = json.loads(DRUG_ENRICHED_PATH.read_text())[dataset]["records"]
        ent = json.loads((ENT_DIR / f"{dataset}_entities.json").read_text())
        plmf = torch.load(ENT_DIR / f"{dataset}_plmf_cache.pt", map_location="cpu")

        nm = len(bidir["mirnas"])
        nd = len(bidir["drugs"])
        cb768 = _l2_norm(xd_graph)
        cb384 = _l2_norm(plmf["drug"].numpy().astype(np.float64))

        seq2rna = {s: plmf["rna"][i].numpy().astype(np.float64) for i, s in enumerate(plmf["sequences"])}
        rna_fm = np.zeros((nm, 640), dtype=np.float64)
        for i, seq in enumerate(ent["sequences"]):
            if seq in seq2rna:
                rna_fm[i] = seq2rna[seq]
        rna_fm = _l2_norm(rna_fm)

        drugs = bidir["drugs"]
        mirnas = bidir["mirnas"]
        d_direct = [d["direct_target_genes"] for d in drugs]
        d_lup = [d["lincs_up_genes"] for d in drugs]
        d_ldn = [d["lincs_dn_genes"] for d in drugs]
        d_dsig = [d["dsigdb_genes"] for d in drugs]
        d_pw = [d["unified_pathways"] for d in drugs]
        d_atc_pharm = [
            sorted(set(_expand_atc(r.get("atc", [])) + r.get("pharm_classes", []) + r.get("chebi_ancestors", [])))
            for r in drug_enr
        ]

        m_mtb = [m["mirtarbase_genes"] for m in mirnas]
        m_ts = [m["targetscan_genes"] for m in mirnas]
        m_pw = [m["pathways"] for m in mirnas]

        cos_direct_mtb, ov_direct_mtb, Sd_direct, Sm_mtb = _shared_tfidf_pair(d_direct, m_mtb)
        cos_direct_ts, _, _, Sm_ts = _shared_tfidf_pair(d_direct, m_ts)
        cos_lup_mtb, _, Sd_lup, _ = _shared_tfidf_pair(d_lup, m_mtb)
        cos_ldn_mtb, _, Sd_ldn, _ = _shared_tfidf_pair(d_ldn, m_mtb)
        cos_lup_ts, _, _, _ = _shared_tfidf_pair(d_lup, m_ts)
        cos_ldn_ts, _, _, _ = _shared_tfidf_pair(d_ldn, m_ts)
        cos_dsig_mtb, _, Sd_dsig, _ = _shared_tfidf_pair(d_dsig, m_mtb)
        cos_pw, ov_pw, Sd_pw, Sm_pw = _shared_tfidf_pair(d_pw, m_pw)
        Sd_atc_pharm = _tfidf_self_sim(d_atc_pharm)

        Sm_rnafm = rna_fm @ rna_fm.T
        Sd_cb = 0.5 * (cb768 @ cb768.T) + 0.5 * (cb384 @ cb384.T)
        Sm_bio = 0.30 * Sm_rnafm + 0.30 * Sm_mtb + 0.20 * Sm_ts + 0.20 * Sm_pw
        Sd_bio = (
            0.15 * Sd_cb
            + 0.20 * Sd_direct
            + 0.15 * Sd_lup
            + 0.15 * Sd_ldn
            + 0.10 * Sd_dsig
            + 0.15 * Sd_pw
            + 0.10 * Sd_atc_pharm
        )

        direct_stack = np.stack([
            0.6 * cos_direct_mtb + 0.4 * cos_direct_ts,
            0.35 * cos_lup_mtb + 0.35 * cos_ldn_mtb + 0.15 * cos_lup_ts + 0.15 * cos_ldn_ts,
            cos_dsig_mtb,
            cos_pw,
        ], axis=-1)

        ops = {
            "direct_stack": direct_stack.astype(np.float32),
            "Sm_bio": Sm_bio.astype(np.float32),
            "Sd_bio": Sd_bio.astype(np.float32),
            "Pm_rnafm": _zero_diag_row_norm(Sm_rnafm).astype(np.float32),
            "Pm_mtb": _zero_diag_row_norm(Sm_mtb).astype(np.float32),
            "Pm_pw": _zero_diag_row_norm(Sm_pw).astype(np.float32),
            "Pm_bio": _zero_diag_row_norm(Sm_bio).astype(np.float32),
            "Pd_direct": _zero_diag_row_norm(Sd_direct).astype(np.float32),
            "Pd_lincs": _zero_diag_row_norm(0.5 * Sd_lup + 0.5 * Sd_ldn).astype(np.float32),
            "Pd_pw": _zero_diag_row_norm(Sd_pw).astype(np.float32),
            "Pd_bio": _zero_diag_row_norm(Sd_bio).astype(np.float32),
        }
        tmp_cache = PRIOR_DIR / f".biobridge_ops_{dataset}.{os.getpid()}.tmp.npz"
        np.savez(tmp_cache, **ops)
        os.replace(tmp_cache, disk_cache)

    if mode == "shuffled":
        rng = np.random.default_rng(shuffle_seed)
        pm = rng.permutation(nm)
        pd_ix = rng.permutation(nd)
        ops = {
            k: (v[np.ix_(pm, pd_ix)] if k == "direct_stack"
                else (v[np.ix_(pm, pm)] if v.shape == (nm, nm) else v[np.ix_(pd_ix, pd_ix)]))
            for k, v in ops.items()
        }

    _CACHE[key] = ops
    return ops


class BioBridgeChannel:
    """Computes the 16-D query-edge-free multi-scale BioBridge pair tensor on GPU from train A."""

    def __init__(self, dataset: str, A: torch.Tensor, xd_graph: torch.Tensor, mode: str = "on", shuffle_seed: int = 20261215):
        self.mode = mode
        device = A.device
        A_bin = (A > 0.5).to(dtype=torch.float32)
        ops = _load_entity_operators(dataset, xd_graph.detach().cpu().numpy(), mode=mode, shuffle_seed=shuffle_seed)

        direct = torch.from_numpy(ops["direct_stack"].astype(np.float32)).to(device)  # (nm, nd, 4)

        def _t(name):
            return torch.from_numpy(ops[name].astype(np.float32)).to(device)

        # Multi-scale exact zero-diagonal LOO Biological Kernel Ridge (lam = 1, 5, 20) on both sides (6 dims)
        kr_list = []
        for lam in (1.0, 5.0, 20.0):
            Hm = _loo_kernel_hat_gpu(ops["Sm_bio"], lam, device)
            Hd = _loo_kernel_hat_gpu(ops["Sd_bio"], lam, device)
            kr_list.append(Hm @ A_bin)
            kr_list.append(A_bin @ Hd.t())

        # Per-modality zero-diagonal propagation + 2-sided bilinear diffusion (6 dims)
        prop_list = kr_list + [
            _t("Pm_rnafm") @ A_bin,
            _t("Pm_mtb") @ A_bin,
            A_bin @ _t("Pd_direct").t(),
            A_bin @ _t("Pd_lincs").t(),
            A_bin @ _t("Pd_pw").t(),
            _t("Pm_bio") @ A_bin @ _t("Pd_bio").t(),
        ]
        prop = torch.stack(prop_list, dim=-1)  # (nm, nd, 12)
        prop = torch.sign(prop) * torch.log1p(prop.abs() * 10.0)
        self.tensor = torch.cat([direct, prop], dim=-1)  # (nm, nd, 16)
        self.dim = self.tensor.shape[-1]

    def __call__(self, r: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        return self.tensor[r, d]
