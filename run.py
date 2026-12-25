#!/usr/bin/env python
"""Train and evaluate BioTopo-MDA on one frozen split.

Examples:
  python run.py --dataset MiDrug --fold 0 --seed 42 --device cuda:0
  python run.py --dataset MDR --fold 3 --seed 42 --device cuda:1 --fusion gate_s
  python run.py --dataset MDS --fold 0 --seed 42 --device cuda:1 --loss focal_bpr
"""
import argparse
from pathlib import Path

import torch

from biotopo_mda.adapter import Adapter
from biotopo_mda.config import ModelConfig
from biotopo_mda.data import build_graph, load_fold, load_split, sha256, split_path
from biotopo_mda.engine import fit, seed_all
from biotopo_mda.pretraining import transfer_bare_head, transfer_matched_model


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=("MiDrug", "MDR", "MDS"), required=True)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--tag", default="BioTopo-MDA")
    p.add_argument("--output", default=str(Path(__file__).resolve().parent / "results"))
    p.add_argument("--fusion", default="concat",
                   choices=("concat", "gate_s", "se", "attn_cat", "moe", "bilin"))
    p.add_argument("--loss", default="bce",
                   choices=("bce", "wbce", "focal", "bpr", "bce_bpr", "focal_bpr"))
    p.add_argument("--pos-weight", type=float, default=None)
    p.add_argument("--gamma", type=float, default=2.0)
    p.add_argument("--rank-weight", type=float, default=0.2)
    p.add_argument("--qis-norm", default="z", choices=("z", "robust", "rank"))
    p.add_argument("--ease-norm", default="bn", choices=("bn", "z", "robust", "rank"))
    p.add_argument("--metapath", default="none", choices=("none", "lnc"))
    p.add_argument("--mae", default="none", choices=("none", "ft", "z", "qncn", "ftz", "shared", "shared-strong", "shared-refined"),
                   help="shared selects the bare/full readout; shared-strong uses 8 contexts and stable fine-tuning; shared-refined is an experimental teacher-guided initialization")
    p.add_argument("--mae-ckpt", default="")
    p.add_argument("--mae-transfer", default="legacy",
                   choices=("legacy", "full", "conv1", "aux", "conv1_aux"))
    p.add_argument("--mae-blend", type=float, default=1.0)
    p.add_argument("--mae-head", action="store_true",
                   help="Transfer the masked-pair bare head; zero-initialize extra concat columns")
    p.add_argument("--mae-matched-model", action="store_true",
                   help="Transfer the configuration-matched model from shared-readout pretraining")
    p.add_argument("--mae-optimizer", action="store_true",
                   help="Continue named RMSprop statistics from shared pretraining")
    p.add_argument("--warmup-epochs", type=int, default=None,
                   help="Linear learning-rate warmup (default: 20 for shared-strong, 0 otherwise)")
    p.add_argument("--validation-only", action="store_true",
                   help="Save validation results and checkpoint without scoring the test set")
    p.add_argument("--select-initial", action="store_true",
                   help="Include the pretrained initialization (epoch zero) in validation selection")
    p.add_argument("--preserve-initial-ap", action="store_true",
                   help="Select higher validation AUC only while retaining the initialization's validation AP")
    p.add_argument("--plm", default="none", choices=("none", "rnafm", "rnafm_cat"))
    p.add_argument("--split-file", default="")
    p.add_argument("--ablate", default="qmp,qis", help="Comma-separated components to disable; QMP is always off")
    p.add_argument("--biobridge", default="res", choices=("none", "on", "shuffled", "res", "res_shuffled"))
    p.add_argument("--bio-lr", type=float, default=0.003)
    p.add_argument("--pair-mod", default="none", choices=("none", "gate", "film"))
    p.add_argument("--bio-ortho", action="store_true")
    p.add_argument("--ortho-weight", type=float, default=0.0)
    p.add_argument("--ortho-batch", type=int, default=1024)
    p.add_argument("--bio-boost", action="store_true")
    p.add_argument("--bio-aux", type=float, default=0.0)
    p.add_argument("--bias-sep", action="store_true")
    p.add_argument("--bias-deg-only", action="store_true")
    p.add_argument("--bias-lr", type=float, default=0.005)
    p.add_argument("--grl-weight", type=float, default=0.0)
    p.add_argument("--grl-alpha", type=float, default=0.2)
    p.add_argument("--nongnn-het", action="store_true")
    p.add_argument("--nongnn-topo-only", action="store_true")
    p.add_argument("--dc-neg-mode", default="none", choices=("none", "pure", "aux", "reweight"))
    p.add_argument("--dc-neg-weight", type=float, default=0.5)
    p.add_argument("--scboost-ortho", action="store_true")
    p.add_argument("--logit-decorr", type=float, default=0.0)
    p.add_argument("--wd-listnet", type=float, default=0.0)
    p.add_argument("--wd-listnet-unobs", type=int, default=0)
    p.add_argument("--pu-mode", default="none", choices=("none", "bin_pu", "nnpu", "pu_auc"))
    p.add_argument("--pu-pi", type=float, default=0.05)
    p.add_argument("--pu-gamma", type=float, default=1.0)
    p.add_argument("--freeze-encoder", action="store_true")
    p.add_argument("--freeze-ease-norm", action="store_true",
                   help="Keep existing EASE normalization statistics during training")
    p.add_argument("--encoder-lr", type=float, default=None)
    p.add_argument("--zero-target-msg", action="store_true")
    p.add_argument("--target-dropout", type=float, default=0.0)
    p.add_argument("--consistency", type=float, default=0.0)
    p.add_argument("--ot-weight", type=float, default=0.0)
    p.add_argument("--ot-dim", type=int, default=128)
    p.add_argument("--ot-batch", type=int, default=256)
    p.add_argument("--ot-eps", type=float, default=0.05)
    p.add_argument("--ot-iters", type=int, default=10)
    p.add_argument("--ot-views", default="endpoint,sp,ease")
    p.add_argument("--select", default="auc", choices=("auc", "aupr"))
    p.add_argument("--ema", type=float, default=None,
                   help="EMA decay (default: .99 for the shared-strong full model, 0 otherwise)")
    p.add_argument("--ema-start", type=int, default=None,
                   help="First EMA epoch (default: 1 for shared-strong, 100 otherwise)")
    args = p.parse_args()
    if args.warmup_epochs is not None and args.warmup_epochs < 0:
        p.error("--warmup-epochs must be nonnegative")
    args.mae_requested = args.mae
    if args.ema is None:
        args.ema = .99 if args.mae in ("shared-strong", "shared-refined") and not args.ablate else 0.
    if args.ema_start is None:
        args.ema_start = 1 if args.mae in ("shared-strong", "shared-refined") else 100
    if args.warmup_epochs is None:
        args.warmup_epochs = 20 if args.mae in ("shared-strong", "shared-refined") else 0
    if args.mae in ("shared", "shared-strong", "shared-refined"):
        off = set(args.ablate.split(",")) if args.ablate else set()
        if off not in (set(), {"qmp", "sp", "ease", "qis"}):
            p.error("Shared pretraining provides the bare-base and complete-model readouts")
        if args.mae_head or args.mae_matched_model:
            p.error("--mae shared selects its readout automatically; omit explicit head-transfer flags")
        if args.mae_blend != 1:
            p.error("Shared pretraining requires full encoder transfer")
        args.mae = "ft"
        args.mae_transfer = "full"
        args.mae_head, args.mae_matched_model = bool(off), not bool(off)
        if args.mae_requested == "shared-refined" and not off:
            args.preserve_initial_ap = True
        args.select_initial = True
        if args.encoder_lr is None:
            args.encoder_lr = 3e-5
        if not args.mae_ckpt:
            strong = args.mae_requested == "shared-strong"
            folder, contexts = ("mae_joint_strong", 8) if strong else ("mae_joint", 4)
            if args.mae_requested == "shared-refined":
                folder, contexts = "mae_joint_refined", 8
            args.mae_ckpt = str(Path(__file__).resolve().parent / folder /
                                f"{args.dataset}_f{args.fold}_s{args.seed}_shared_c{contexts}_b0.25.pt")
    args.split_sha256 = sha256(args.split_file) if args.split_file else sha256(split_path(args.dataset, args.fold))
    args.cfg = dict(fusion=args.fusion, ease_norm=args.ease_norm, metapath=args.metapath, mae=args.mae,
                    mae_transfer=args.mae_transfer, mae_blend=args.mae_blend, ablate=args.ablate,
                    biobridge=args.biobridge, pair_mod=args.pair_mod,
                    bias_sep=args.bias_sep, bias_deg_only=args.bias_deg_only,
                    grl_weight=args.grl_weight, nongnn_het=args.nongnn_het,
                    nongnn_topo_only=args.nongnn_topo_only)
    if args.preserve_initial_ap and (not args.select_initial or args.select != "auc"):
        p.error("--preserve-initial-ap requires epoch-zero selection by validation AUC")

    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    seed_all(args.seed)
    data = load_split(args.split_file) if args.split_file else load_fold(args.dataset, args.fold)
    graph = build_graph(data, args.dataset)
    if args.plm != "none":
        assert args.dataset in ("MDR", "MDS"), "rnafm replacement is defined for the 80-d MDR/MDS graphs"
        assert args.mae == "none", "pretrained MAE weights are tied to the original 80-d features"
        feat = torch.load(Path(__file__).resolve().parent / "plm" / f"{args.dataset}_rnafm.pt",
                          map_location="cpu")
        assert feat["x"].shape[0] == graph["miRNA"].num_nodes
        x = feat["x"].float()
        graph["miRNA"].x = torch.cat([graph["miRNA"].x.float(), x], 1) if args.plm == "rnafm_cat" else x
    kwargs = dict(pos_weight=args.pos_weight, gamma=args.gamma, rank_weight=args.rank_weight)
    mae_state = None
    if args.mae != "none":
        ckpt = Path(args.mae_ckpt) if args.mae_ckpt else (
            Path(__file__).resolve().parent / "mae" / f"{args.dataset}_f{args.fold}_s{args.seed}.pt")
        checkpoint = torch.load(ckpt, map_location=args.device)
        if args.mae_requested in ("shared", "shared-strong", "shared-refined") and checkpoint.get("objective") != "cross_fitted_shared_readout":
            raise ValueError("--mae shared requires a shared-readout pretraining checkpoint")
        if args.mae_requested == "shared-strong":
            expected = dict(contexts=8, epochs=400, bare_weight=.25, feature_weight=.1)
            if (any(checkpoint.get(key) != value for key,value in expected.items())
                    or checkpoint.get("negative_mode", "uniform") != "uniform"
                    or checkpoint.get("rank_weight", 0) or checkpoint.get("ema", 0)
                    or checkpoint.get("readout_refinement")):
                raise ValueError("--mae shared-strong requires the fixed 8-context, 400-epoch recipe")
        if args.mae_requested == "shared-refined":
            refinement = checkpoint.get("readout_refinement", {})
            expected = dict(recipe="teacher_encoder_selected", epochs=160, contexts=32,
                            encoder_frozen=True, adopt_teacher=True, select_full=True,
                            copy_verified_bare=True)
            if any(refinement.get(key) != value for key,value in expected.items()):
                raise ValueError("--mae shared-refined requires the fixed teacher-guided, selected full-readout checkpoint")
        if "split_sha256" in checkpoint and checkpoint["split_sha256"] != args.split_sha256:
            raise ValueError("Pretraining checkpoint belongs to a different split")
        for field in ("dataset", "fold", "seed"):
            if field in checkpoint and checkpoint[field] != getattr(args, field):
                raise ValueError(f"Pretraining checkpoint {field} does not match the run")
        mae_state = checkpoint["state"]
        args.mae_ckpt = str(ckpt)
        args.mae_checkpoint_sha256 = sha256(ckpt)
    adapter = Adapter(data, graph, args.device, ModelConfig(**args.cfg),
                      loss=args.loss, loss_kwargs=kwargs, qis_norm=args.qis_norm, mae_state=mae_state,
                      target_dropout=args.target_dropout, consistency=args.consistency,
                      ot_weight=args.ot_weight, ot_dim=args.ot_dim, ot_batch=args.ot_batch,
                      ot_eps=args.ot_eps, ot_iters=args.ot_iters, ot_views=args.ot_views,
                      dataset=args.dataset, bio_shuffle_seed=20261215 + args.fold * 100 + args.seed,
                      bio_ortho=args.bio_ortho, ortho_weight=args.ortho_weight,
                      ortho_batch=args.ortho_batch, bio_boost=args.bio_boost, bio_aux=args.bio_aux,
                      dc_neg_mode=args.dc_neg_mode, dc_neg_weight=args.dc_neg_weight,
                      scboost_ortho=args.scboost_ortho, logit_decorr=args.logit_decorr,
                      wd_listnet=args.wd_listnet, wd_listnet_unobs=args.wd_listnet_unobs,
                      pu_mode=args.pu_mode, pu_pi=args.pu_pi, pu_gamma=args.pu_gamma,
                      bias_lr=args.bias_lr, grl_alpha=args.grl_alpha)
    if args.mae_head:
        if args.mae_matched_model:
            raise ValueError("Choose either the bare head or the configuration-matched model")
        if args.mae != "ft" or "head_state" not in checkpoint:
            raise ValueError("Head transfer requires a matching masked-pair checkpoint and mae=ft")
        extra = transfer_bare_head(adapter.model, checkpoint["head_state"])
        adapter.note += f" | masked-pair pretrained head; {extra} extra concat columns initialized to zero"
    if args.mae_matched_model:
        if args.mae != "ft" or "full_state" not in checkpoint:
            raise ValueError("Matched-model transfer requires a shared-readout checkpoint and mae=ft")
        for field in ("ablate", "fusion", "ease_norm", "metapath"):
            if checkpoint["readout_cfg"][field] != getattr(args, field):
                raise ValueError(f"Pretraining readout configuration differs: {field}")
        for key, value in checkpoint["state"].items():
            if not torch.equal(value, checkpoint["full_state"]["encoder.original." + key]):
                raise ValueError("Bare and full readouts do not share the pretrained encoder")
        transfer_matched_model(adapter.model, checkpoint["full_state"])
        adapter.note += " | shared encoder and configuration-matched pretrained readout"
    if args.mae_optimizer:
        if (args.mae != "ft" or args.mae_transfer != "full" or args.mae_blend != 1
                or not (args.mae_head or args.mae_matched_model) or "optimizer_state" not in checkpoint
                or checkpoint.get("ema", 0)):
            raise ValueError("Optimizer continuation requires a matching shared checkpoint with named statistics")
        if args.mae_head and set(args.ablate.split(",")) != {"qmp", "sp", "ease", "qis"}:
            raise ValueError("Bare optimizer continuation requires the exact bare architecture")
        adapter.pretrained_optimizer_state = checkpoint["optimizer_state"]
    if args.freeze_encoder:
        for p in adapter.model.encoder.parameters():
            p.requires_grad_(False)
    if args.zero_target_msg:
        enc = adapter.model.encoder.original
        for e in (("miRNA", "MiDrug", "drug"), ("drug", "rev_MiDrug", "miRNA")):
            for conv in (enc.conv1, enc.conv2):
                lin = conv["__".join(e)].lin_msg
                torch.nn.init.zeros_(lin.weight)
                if lin.bias is not None:
                    torch.nn.init.zeros_(lin.bias)
                lin.weight.requires_grad_(False)
    fit(adapter, data, args)


if __name__ == "__main__":
    main()
