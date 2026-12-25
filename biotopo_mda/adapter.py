"""Assembles the frozen data, pair channels, fusion head and training recipe.

``loss`` / ``qis_norm`` and the ``ModelConfig`` fields are the experimental
switches; every default reproduces the released run.
"""
import torch
import torch.nn.functional as F

from .biobridge import BioBridgeChannel
from .config import ModelConfig
from .data import structure_data
from .losses import make_loss
from .mechanisms import (
    NonGNNTopoComputer,
    UnobsDrugNegSampler,
    WithinDrugListNet,
    bin_pu_bce_loss,
    dc_reweight_bce,
    logit_decorr_loss,
    nnpu_bce_loss,
    pu_auc_loss,
    scboost_ortho_loss,
    within_drug_listnet_from_pos_neg,
)
from .model import BioTopoMDA
from .normalize import Normalizer
from .ortho import branch_decorr_loss, orthogonalize_bio_against_ease
from .ot import view_alignment_loss
from .pair_channels import PairStruct
from .pretraining import transfer_encoder

NOTE = ("BioTopo-MDA: pinned two-layer GeneralConv encoder (hidden 256, "
        "relation mean); m1=False permanently; SP-RNCN (co,knn,dknn; four pools); "
        "MC-EASE (lambda=10,50, both sides); BioBridge residual calibration; "
        "shared training-positive graph only; validation-AUC checkpoint selection; "
        "RMSprop 1e-4, alpha .99, 300 epochs.")


class Adapter:
    def __init__(self, data, graph, device, cfg=None, loss="bce", loss_kwargs=None, qis_norm="z",
                 mae_state=None, target_dropout=0.0, consistency=0.0,
                 ot_weight=0.0, ot_dim=128, ot_batch=256, ot_eps=0.05, ot_iters=10,
                 ot_views="endpoint,sp,ease", dataset=None, bio_shuffle_seed=20261215,
                 bio_ortho=False, ortho_weight=0.0, ortho_batch=1024, bio_boost=False, bio_aux=0.0,
                 dc_neg_mode="none", dc_neg_weight=0.5, scboost_ortho=False, logit_decorr=0.0,
                 wd_listnet=0.0, wd_listnet_unobs=0, pu_mode="none", pu_pi=0.05, pu_gamma=1.0,
                 bias_lr=0.005, grl_alpha=0.2):
        self.cfg = cfg or ModelConfig()
        if consistency > 0:
            raise ValueError("The historical QMP consistency objective is disabled; m1=False")
        self.graph = graph.to(device)
        self.D = structure_data(self.graph)
        pos = self.graph["miRNA", "MiDrug", "drug"].edge_index.t()
        self.ps = PairStruct(self.D, pos, self.cfg)
        self.pairs = {p: torch.as_tensor(data[p + "_pairs"].T, dtype=torch.long, device=device)
                      for p in ("train", "val", "test")}
        self.y = torch.as_tensor(data["train_y"], dtype=torch.float, device=device)
        self.pos_edges = pos.detach().clone()
        self.target_dropout = target_dropout
        self.consistency = consistency
        self.ot_weight = float(ot_weight)
        self.ot_dim = int(ot_dim)
        self.ot_batch = int(ot_batch)
        self.ot_eps = float(ot_eps)
        self.ot_iters = int(ot_iters)
        self.ot_views = [v.strip() for v in ot_views.split(",") if v.strip()]
        self.ot_groups = {}
        self.bio_ortho = bool(bio_ortho)
        self.ortho_weight = float(ortho_weight)
        self.ortho_batch = int(ortho_batch)
        self.bio_boost = bool(bio_boost)
        self.bio_aux = float(bio_aux)
        self.dc_neg_mode = str(dc_neg_mode)
        self.dc_neg_weight = float(dc_neg_weight)
        self.scboost_ortho = bool(scboost_ortho)
        self.logit_decorr = float(logit_decorr)
        self.wd_listnet = float(wd_listnet)
        self.wd_listnet_unobs = int(wd_listnet_unobs)
        self.pu_mode = str(pu_mode)
        self.pu_pi = float(pu_pi)
        self.pu_gamma = float(pu_gamma)
        self.bias_lr = float(bias_lr)
        self.grl_alpha = float(grl_alpha)
        raw_q = self.ps.qis(*self.pairs["train"])
        self.qn = Normalizer(qis_norm).fit(raw_q)
        self.qis = {p: self.qn(self.ps.qis(*idx)) for p, idx in self.pairs.items()}
        raw_e = {p: self.ps.ease(*idx) for p, idx in self.pairs.items()}
        self.ease_norm_obj = None
        if self.cfg.ease_norm == "bn":
            self.ease = raw_e
        else:
            en = Normalizer(self.cfg.ease_norm).fit(raw_e["train"])
            self.ease_norm_obj = en
            self.ease = {p: en(x) for p, x in raw_e.items()}
        self.dense = (self.D.xr, self.D.xd, self.D.Sr1, self.D.Sd1, self.ps.A)
        self.bio = {p: None for p in ("train", "val", "test")}
        self.bb = None
        self.bio_norm_obj = None
        n_bio = 0
        if getattr(self.cfg, "biobridge", "none") != "none":
            assert dataset is not None, "dataset must be provided when cfg.biobridge != 'none'"
            bb_mode = "shuffled" if "shuffled" in self.cfg.biobridge else "on"
            bb = BioBridgeChannel(dataset, self.ps.A, self.D.xd, mode=bb_mode, shuffle_seed=bio_shuffle_seed)
            self.bb = bb
            raw_bio = {p: bb(*idx) for p, idx in self.pairs.items()}
            if self.bio_ortho:
                raw_bio = orthogonalize_bio_against_ease(raw_bio, raw_e)
            bn = Normalizer("z").fit(raw_bio["train"])
            self.bio_norm_obj = bn
            self.bio = {p: bn(x) for p, x in raw_bio.items()}
            n_bio = bb.dim
        # Query-masked log-degree stats (strictly from training pairs & train A)
        tr_r, tr_d = self.pairs["train"]
        tr_q = self.ps.qvals(tr_r, tr_d)
        tr_ldm = torch.log1p((self.ps.deg_r[tr_r] - tr_q).clamp(min=0.0))
        tr_ldd = torch.log1p((self.ps.deg_d[tr_d] - tr_q).clamp(min=0.0))
        self._ldm_mu, self._ldm_sd = tr_ldm.mean(), tr_ldm.std().clamp(min=1e-6)
        self._ldd_mu, self._ldd_sd = tr_ldd.mean(), tr_ldd.std().clamp(min=1e-6)
        self.deg_feats = {p: self._compute_deg_feats(*idx)[:2] for p, idx in self.pairs.items()}
        self.train_deg_d_q = self._compute_deg_feats(*self.pairs["train"])[2]
        # Optional non-GNN topology computer
        self.nongnn_comp = None
        self.nongnn_norm_obj = None
        self.nongnn_topo = {p: None for p in ("train", "val", "test")}
        if getattr(self.cfg, "nongnn_het", False):
            self.nongnn_comp = NonGNNTopoComputer(self.ps)
            raw_nt = {p: self.nongnn_comp(*idx) for p, idx in self.pairs.items()}
            nn_norm = Normalizer("z").fit(raw_nt["train"])
            self.nongnn_norm_obj = nn_norm
            self.nongnn_topo = {p: nn_norm(x) for p, x in raw_nt.items()}
        # Optional train-only unobserved negative sampler & ListNet index
        need_sampler = (self.dc_neg_mode in ("pure", "aux")) or (self.wd_listnet_unobs > 0)
        self.unobs_sampler = UnobsDrugNegSampler(self.ps.A) if need_sampler else None
        self.train_pos_pairs = self.pairs["train"][:, self.y > 0.5]
        self.wd_listnet_obj = WithinDrugListNet(self.pairs["train"], self.y) if (self.wd_listnet > 0 and self.wd_listnet_unobs == 0) else None
        self.model = BioTopoMDA(self.graph, self.ps, raw_q.shape[1], raw_e["train"].shape[1], self.cfg,
                             mae_state=mae_state, n_bio=n_bio).to(device)
        self.criterion = make_loss(loss, **(loss_kwargs or {}))
        self.note = NOTE + self._variant_note(loss, qis_norm)
        with torch.no_grad():
            self.model.encoder(self.graph.x_dict, self.graph.edge_index_dict)
        if self.cfg.mae_transfer != "legacy":
            if self.cfg.mae != "ft" or mae_state is None:
                raise ValueError("Controlled encoder transfer requires --mae ft")
            self.transferred_keys = transfer_encoder(self.model.encoder.original, mae_state,
                                                     self.cfg.mae_transfer, self.cfg.mae_blend)
        if self.ot_weight > 0:
            # infer view widths from the actual channel groups
            cfgm = self.cfg
            sp_width = sum(self.ps.ncn_widths(cfgm)) if self.model.sp_on else 0
            cursor = 2
            widths = {"endpoint": 2 * cfgm.hidden}
            if self.model.sp_on:
                widths["sp"] = sp_width; cursor += len(self.ps.ncn_widths(cfgm))
            if self.model.qis_on:
                widths["qis"] = cfgm.hidden; cursor += 1
            if self.model.ease_on:
                widths["ease"] = cfgm.hidden; cursor += 1
            self.ot_heads = torch.nn.ModuleDict({
                name: torch.nn.Sequential(torch.nn.Linear(widths[name], self.ot_dim),
                                          torch.nn.LeakyReLU(0.1),
                                          torch.nn.Linear(self.ot_dim, self.ot_dim))
                for name in self.ot_views
            }).to(device)
            self.ot_heads.train()
            # store slices corresponding to each view in the parts list
            pos = 2
            self.ot_slices = {"endpoint": (0, 2)}
            if self.model.sp_on:
                self.ot_slices["sp"] = (pos, pos + len(self.ps.ncn_widths(cfgm))); pos += len(self.ps.ncn_widths(cfgm))
            if self.model.qis_on:
                self.ot_slices["qis"] = (pos, pos + 1); pos += 1
            if self.model.ease_on:
                self.ot_slices["ease"] = (pos, pos + 1); pos += 1
            # register heads as submodule of model so the standard optimizer trains them
            self.model.ot_heads = self.ot_heads

    def _variant_note(self, loss, qis_norm):
        cfg = self.cfg
        bits = []
        if cfg.fusion != "concat":
            bits.append(f"fusion={cfg.fusion}")
        if loss != "bce":
            bits.append(f"loss={loss}")
        if qis_norm != "z":
            bits.append(f"qis_norm={qis_norm}")
        if cfg.ease_norm != "bn":
            bits.append(f"ease_norm={cfg.ease_norm}")
        if cfg.metapath != "none":
            bits.append(f"metapath={cfg.metapath}")
        if cfg.mae != "none":
            bits.append(f"mae={cfg.mae}")
        if cfg.mae_transfer != "legacy":
            bits.append(f"mae_transfer={cfg.mae_transfer}, blend={cfg.mae_blend:g}")
        if getattr(self.cfg, "biobridge", "none") != "none":
            bits.append(f"biobridge={self.cfg.biobridge}")
        if getattr(self.cfg, "pair_mod", "none") != "none":
            bits.append(f"pair_mod={self.cfg.pair_mod}")
        if getattr(self, "bio_ortho", False):
            bits.append("bio_ortho=1")
        if getattr(self, "ortho_weight", 0) > 0:
            bits.append(f"ortho_weight={self.ortho_weight:g}")
        if getattr(self, "bio_boost", False):
            bits.append("bio_boost=1")
        if getattr(self, "bio_aux", 0.0) > 0:
            bits.append(f"bio_aux={self.bio_aux:g}")
        if getattr(self, "ot_weight", 0) > 0:
            bits.append(f"ot_weight={self.ot_weight:g}, ot_views={'+'.join(self.ot_views)}, ot_dim={self.ot_dim}")
        if getattr(self.cfg, "bias_sep", False):
            bits.append("bias_sep=1")
        if getattr(self.cfg, "grl_weight", 0.0) > 0:
            bits.append(f"grl={self.cfg.grl_weight:g}")
        if getattr(self.cfg, "nongnn_het", False):
            bits.append("nongnn_het=1")
        if getattr(self, "dc_neg_mode", "none") != "none":
            bits.append(f"dc_neg={self.dc_neg_mode}({self.dc_neg_weight:g})")
        if getattr(self, "scboost_ortho", False):
            bits.append("scboost_ortho=1")
        if getattr(self, "logit_decorr", 0.0) > 0:
            bits.append(f"logit_decorr={self.logit_decorr:g}")
        if getattr(self, "wd_listnet", 0.0) > 0:
            bits.append(f"wd_listnet={self.wd_listnet:g}(u={self.wd_listnet_unobs})")
        if getattr(self, "pu_mode", "none") != "none":
            bits.append(f"pu={self.pu_mode}")
        return (" | variant: " + ", ".join(bits)) if bits else ""

    def _compute_deg_feats(self, r: torch.Tensor, d: torch.Tensor):
        q = self.ps.qvals(r, d)
        dm_q = (self.ps.deg_r[r] - q).clamp(min=0.0)
        dd_q = (self.ps.deg_d[d] - q).clamp(min=0.0)
        z_dm = (torch.log1p(dm_q) - self._ldm_mu) / self._ldm_sd
        z_dd = (torch.log1p(dd_q) - self._ldd_mu) / self._ldd_sd
        return z_dm, z_dd, dd_q

    def _forward_arbitrary(self, pairs_2xn: torch.Tensor, freeze_bn: bool = True):
        """Evaluate model(return_aux=True) on arbitrary train-only pairs (r, d)."""
        r, d = pairs_2xn
        qis = self.qn(self.ps.qis(r, d)) if self.model.qis_on else self.qis["train"][:1]
        ease_raw = self.ps.ease(r, d)
        ease = ease_raw if self.ease_norm_obj is None else self.ease_norm_obj(ease_raw)
        bio = self.bio_norm_obj(self.bb(r, d)) if self.bb is not None else None
        deg_f = self._compute_deg_feats(r, d)[:2]
        nt = self.nongnn_norm_obj(self.nongnn_comp(r, d)) if self.nongnn_comp is not None else None
        eb_was_train = self.model.eb.training if self.model.eb is not None else False
        if freeze_bn and self.model.eb is not None:
            self.model.eb.eval()
        out, aux = self.model(pairs_2xn, self.ps, qis, ease, self.dense, return_aux=True,
                              bio=bio, deg_feats=deg_f, nongnn_topo=nt)
        if freeze_bn and self.model.eb is not None and eb_was_train:
            self.model.eb.train()
        return out, aux

    def make_optimizer(self, args):
        enc_lr = getattr(args, "encoder_lr", None)
        bio_lr = getattr(args, "bio_lr", None)
        fast_params = []
        if getattr(self.model, "bio_res_head", None) is not None:
            fast_params += list(self.model.bio_res_head.parameters())
        if getattr(self.model, "nongnn_head", None) is not None:
            fast_params += list(self.model.nongnn_head.parameters())
        bias_params = list(self.model.pop_bias.parameters()) if getattr(self.model, "pop_bias", None) is not None else []
        disc_params = list(self.model.deg_disc.parameters()) if getattr(self.model, "deg_disc", None) is not None else []
        need_groups = bool(enc_lr or (bio_lr and fast_params) or bias_params or disc_params)
        if need_groups:
            enc = list(self.model.encoder.parameters())
            enc_ids = {id(p) for p in enc}
            fast_ids = {id(p) for p in fast_params}
            bias_ids = {id(p) for p in bias_params}
            disc_ids = {id(p) for p in disc_params}
            groups = []
            used = set()
            if enc_lr:
                groups.append({"params": enc, "lr": enc_lr}); used |= enc_ids
            if bio_lr and fast_params:
                groups.append({"params": fast_params, "lr": bio_lr}); used |= fast_ids
            if bias_params:
                groups.append({"params": bias_params, "lr": self.bias_lr}); used |= bias_ids
            if disc_params:
                groups.append({"params": disc_params, "lr": 1e-3}); used |= disc_ids
            rest = [p for p in self.model.parameters() if id(p) not in used]
            if rest:
                groups.append({"params": rest, "lr": args.lr})
            return torch.optim.RMSprop(groups, alpha=0.99, weight_decay=args.wd)
        return torch.optim.RMSprop(self.model.parameters(), lr=args.lr, alpha=0.99, weight_decay=args.wd)

    def logits(self, part, use_qmp=None):
        return self.model(self.pairs[part], self.ps, self.qis[part], self.ease[part], self.dense,
                          use_qmp=use_qmp, bio=self.bio[part], deg_feats=self.deg_feats[part],
                          nongnn_topo=self.nongnn_topo[part])

    def _base_loss(self, logits: torch.Tensor, y: torch.Tensor, epoch: int, deg_d_q: torch.Tensor = None) -> torch.Tensor:
        if self.dc_neg_mode == "reweight" and deg_d_q is not None:
            return dc_reweight_bce(logits, y, deg_d_q)
        if self.pu_mode == "bin_pu":
            return bin_pu_bce_loss(logits, y, epoch, warmup=40, gamma=self.pu_gamma)
        if self.pu_mode == "nnpu":
            return nnpu_bce_loss(logits, y, pi=self.pu_pi)
        if self.pu_mode == "pu_auc":
            return pu_auc_loss(logits, y, margin=0.6, n_neg=32, aux_weight=0.5)
        return self.criterion(logits, y)

    def train_epoch(self, optimizer, epoch):
        if self.target_dropout > 0:
            keep = torch.rand(len(self.pos_edges), device=self.pos_edges.device) >= self.target_dropout
            self.model.set_target_edges(self.pos_edges[keep])
        optimizer.zero_grad()
        has_mech = (
            self.bio_boost or self.bio_aux > 0 or self.ortho_weight > 0
            or self.dc_neg_mode != "none" or self.scboost_ortho or self.logit_decorr > 0
            or self.wd_listnet > 0 or self.pu_mode != "none"
            or self.model.bias_sep or self.model.grl_weight > 0 or self.model.nongnn_het
        )
        if self.consistency > 0:
            la = self.logits("train")
            lb = self.logits("train", use_qmp=True)
            loss = self.criterion(la, self.y) + self.criterion(lb, self.y) \
                + self.consistency * F.mse_loss(torch.sigmoid(la), torch.sigmoid(lb))
        elif self.ot_weight > 0:
            logits, parts = self.model(self.pairs["train"], self.ps, self.qis["train"],
                                       self.ease["train"], self.dense, return_parts=True, bio=self.bio["train"],
                                       deg_feats=self.deg_feats["train"], nongnn_topo=self.nongnn_topo["train"])
            loss = self.criterion(logits, self.y)
            # random subset of training pairs for stable/cheap Sinkhorn OT
            n = len(self.y)
            b = min(self.ot_batch, n)
            idx = torch.randperm(n, device=self.y.device)[:b]
            views = []
            for name in self.ot_views:
                lo, hi = self.ot_slices[name]
                raw = torch.cat(parts[lo:hi], dim=-1)[idx]
                views.append(self.ot_heads[name](raw))
            loss = loss + self.ot_weight * view_alignment_loss(views, self.ot_eps, self.ot_iters)
        elif has_mech:
            if self.dc_neg_mode == "pure":
                # Pure ICML'25 degree-corrected negatives replace frozen train negatives
                pos_p = self.train_pos_pairs
                r_neg = self.unobs_sampler.sample_for_drugs(pos_p[1])
                neg_p = torch.stack([r_neg, pos_p[1]], dim=0)
                batch_pairs = torch.cat([pos_p, neg_p], dim=1)
                batch_y = torch.cat([torch.ones(pos_p.shape[1], device=self.y.device),
                                     torch.zeros(neg_p.shape[1], device=self.y.device)], dim=0)
                logits, aux = self._forward_arbitrary(batch_pairs, freeze_bn=False)
                z_dm, z_dd, deg_d_q = self._compute_deg_feats(*batch_pairs)
            else:
                batch_y = self.y
                logits, aux = self.model(self.pairs["train"], self.ps, self.qis["train"],
                                         self.ease["train"], self.dense, return_aux=True,
                                         bio=self.bio["train"], deg_feats=self.deg_feats["train"],
                                         nongnn_topo=self.nongnn_topo["train"])
                z_dm, z_dd = self.deg_feats["train"]
                deg_d_q = self.train_deg_d_q

            if self.bio_boost:
                assert aux["bio_out"] is not None, "--bio-boost requires --biobridge res"
                loss_main = self._base_loss(aux["main_out"], batch_y, epoch, deg_d_q=deg_d_q)
                if self.scboost_ortho:
                    loss_bio = scboost_ortho_loss(aux["main_out"], aux["bio_out"], batch_y, z_dm, z_dd)
                else:
                    loss_bio = self._base_loss(aux["main_out"].detach() + aux["bio_out"], batch_y, epoch, deg_d_q=deg_d_q)
                loss = loss_main + loss_bio
                if aux["nongnn_out"] is not None:
                    base_det = (aux["main_out"] + aux["bio_out"]).detach()
                    loss = loss + self._base_loss(base_det + aux["nongnn_out"], batch_y, epoch, deg_d_q=deg_d_q)
            elif self.bio_aux > 0:
                assert aux["bio_out"] is not None, "--bio-aux requires --biobridge res"
                loss = self._base_loss(logits, batch_y, epoch, deg_d_q=deg_d_q) \
                    + self.bio_aux * self._base_loss(aux["main_out"], batch_y, epoch, deg_d_q=deg_d_q)
            else:
                loss = self._base_loss(logits, batch_y, epoch, deg_d_q=deg_d_q)
                if aux["nongnn_out"] is not None:
                    base_det = (aux["main_out"] + (aux["bio_out"] if aux["bio_out"] is not None else 0.0)).detach()
                    loss = loss + self._base_loss(base_det + aux["nongnn_out"], batch_y, epoch, deg_d_q=deg_d_q)

            # Explicit popularity bias L2 regularization
            if self.model.pop_bias is not None:
                loss = loss + 1e-4 * self.model.pop_bias.reg_loss()

            # FairACE GRL degree discriminator on penultimate fusion embedding h
            if self.model.deg_disc is not None:
                deg_target = torch.stack([z_dm, z_dd], dim=1)
                deg_pred = self.model.deg_disc(aux["h"], alpha=self.grl_alpha)
                loss = loss + self.model.grl_weight * F.mse_loss(deg_pred, deg_target)

            # HGEN-style logit decorrelation on BioBridge residual
            if self.logit_decorr > 0 and aux["bio_out"] is not None:
                loss = loss + self.logit_decorr * logit_decorr_loss(aux["bio_out"], aux["main_out"], z_dd, z_dm)

            # ICML'25 auxiliary degree-corrected negative BCE (same-drug unobserved negatives)
            if self.dc_neg_mode == "aux":
                pos_p = self.train_pos_pairs
                r_neg = self.unobs_sampler.sample_for_drugs(pos_p[1])
                neg_p = torch.stack([r_neg, pos_p[1]], dim=0)
                dc_pairs = torch.cat([pos_p, neg_p], dim=1)
                dc_y = torch.cat([torch.ones(pos_p.shape[1], device=self.y.device),
                                  torch.zeros(neg_p.shape[1], device=self.y.device)], dim=0)
                dc_logits, dc_aux = self._forward_arbitrary(dc_pairs, freeze_bn=True)
                # When bias_sep is active, supervise interaction_out directly so popularity stays in pop_bias!
                dc_main = dc_aux["interaction_out"] if self.model.bias_sep else dc_aux["main_out"]
                if self.bio_boost and dc_aux["bio_out"] is not None:
                    dc_loss = F.binary_cross_entropy_with_logits(dc_main, dc_y) \
                        + F.binary_cross_entropy_with_logits(dc_main.detach() + dc_aux["bio_out"], dc_y)
                else:
                    dc_loss = F.binary_cross_entropy_with_logits(dc_logits, dc_y)
                loss = loss + self.dc_neg_weight * dc_loss

            # NerLTR-DTA Within-Drug ListNet ranking loss
            if self.wd_listnet > 0:
                if self.wd_listnet_unobs > 0:
                    # Sample unobserved miRNAs per drug that appears in train positives
                    pos_mask = self.y > 0.5
                    pos_d = self.pairs["train"][1][pos_mask]
                    uniq_d = torch.unique(pos_d)
                    rep_d = uniq_d.repeat_interleave(self.wd_listnet_unobs)
                    r_neg = self.unobs_sampler.sample_for_drugs(rep_d)
                    neg_p = torch.stack([r_neg, rep_d], dim=0)
                    neg_logits, neg_aux = self._forward_arbitrary(neg_p, freeze_bn=True)
                    if self.bio_boost and aux["bio_out"] is not None:
                        pos_m = aux["main_out"][pos_mask]
                        neg_m = neg_aux["main_out"]
                        ln_main = within_drug_listnet_from_pos_neg(pos_m, pos_d, neg_m, rep_d)
                        ln_bio = within_drug_listnet_from_pos_neg(
                            pos_m.detach() + aux["bio_out"][pos_mask], pos_d,
                            neg_m.detach() + neg_aux["bio_out"], rep_d,
                        )
                        loss = loss + self.wd_listnet * (ln_main + ln_bio)
                    else:
                        loss = loss + self.wd_listnet * within_drug_listnet_from_pos_neg(
                            logits[pos_mask], pos_d, neg_logits, rep_d
                        )
                elif self.wd_listnet_obj is not None:
                    if self.bio_boost and aux["bio_out"] is not None:
                        loss = loss + self.wd_listnet * (
                            self.wd_listnet_obj(aux["main_out"])
                            + self.wd_listnet_obj(aux["main_out"].detach() + aux["bio_out"])
                        )
                    else:
                        loss = loss + self.wd_listnet * self.wd_listnet_obj(logits)

            if self.ortho_weight > 0:
                parts = aux["parts"]
                n = len(batch_y)
                b = min(self.ortho_batch, n)
                idx = torch.randperm(n, device=self.y.device)[:b]
                branches = [torch.cat(parts[:2], dim=-1)[idx]]
                pos = 2
                if self.model.sp_on:
                    k_sp = len(self.ps.ncn_widths(self.cfg))
                    branches.append(torch.cat(parts[pos:pos + k_sp], dim=-1)[idx])
                    pos += k_sp
                if self.model.qis_on:
                    pos += 1
                if self.model.ease_on:
                    branches.append(parts[pos][idx])
                    pos += 1
                if aux["bio_h"] is not None:
                    branches.append(aux["bio_h"][idx])
                loss = loss + self.ortho_weight * branch_decorr_loss(branches)
        else:
            loss = self.criterion(self.logits("train"), self.y)
        loss.backward()
        optimizer.step()
        return float(loss.detach())

    def predict(self, part):
        if self.target_dropout > 0:
            self.model.set_target_edges(self.pos_edges)
        return self.logits(part).sigmoid().cpu().numpy()
