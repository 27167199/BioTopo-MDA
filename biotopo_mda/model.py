"""BioTopo-MDA fusion head.

The released recipe concatenates the channel groups

    [ z_m | z_d | SP-RNCN x 4 | QIS | MC-EASE ]  ->  1280 -> 512 -> 256 -> 1

``cfg.fusion`` selects an alternative channel-adaptive combination (default
``concat`` reproduces the released head exactly):

``gate_s``    one learned scalar gate per channel, ``2*sigmoid(g)`` (identity at init)
``se``        squeeze-and-excitation gate per channel, content-conditioned
``attn_cat``  softmax attention over channels; fused vector concatenated with the channels
``moe``       gated sum of per-channel expert logits added to the MLP logit
``bilin``     low-rank bilinear miRNA-drug interaction added to the MLP logit

``cfg.mae`` connects a FSC-MAE pretrained encoder (``experiments/pretrain_mae.py``):

``ft``     initialise the encoder with the pretrained weights, then fine-tune
``z``      keep the pretrained encoder frozen and add its pooled 2-hop states
           as an extra channel group (QMP-corrected with the frozen weights)
``qncn``   keep it frozen and use its states for the SP-RNCN path pooling

``cfg.metapath == "lnc"`` appends the miRNA-lncRNA-drug metapath channel
(MiDrug is the only frozen graph with a third node type).
"""
import torch
import torch.nn.functional as F
from torch.nn import Linear

from .encoder import QueryHollowEncoder
from .mechanisms import DegreeDiscriminator, NonGNNHetHead, PopularityBias


class ChannelGate(torch.nn.Module):
    """Squeeze-and-excitation gate of one channel group (identity at init)."""

    def __init__(self, width, reduction=8):
        super().__init__()
        r = max(4, width // reduction)
        self.fc1 = Linear(width, r)
        self.fc2 = Linear(r, width)
        torch.nn.init.zeros_(self.fc2.weight)
        torch.nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        s = x.mean(0, keepdim=True)
        return x * (2.0 * torch.sigmoid(self.fc2(F.leaky_relu(self.fc1(s), 0.1))))


class ChannelAttention(torch.nn.Module):
    """Softmax attention over channel groups."""

    def __init__(self, widths, hidden):
        super().__init__()
        self.proj = torch.nn.ModuleList([Linear(w, hidden) for w in widths])
        h = max(16, hidden // 8)
        self.score = torch.nn.Sequential(Linear(hidden, h), torch.nn.Tanh(), Linear(h, 1))

    def forward(self, parts):
        e = [F.leaky_relu(p(x), 0.1) for p, x in zip(self.proj, parts)]
        a = torch.softmax(torch.cat([self.score(x) for x in e], 1), 1)
        return sum(a[:, i:i + 1] * e[i] for i in range(len(e))), a


class Expert(torch.nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.net = torch.nn.Sequential(Linear(width, hidden), torch.nn.LeakyReLU(0.1), Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).view(-1)


class BioBridgeResidualHead(torch.nn.Module):
    """Lightweight zero-initialized residual readout inside BioBridge (~1.2K params)."""

    def __init__(self, n_bio, hidden=64, dropout=0.2):
        super().__init__()
        self.norm = torch.nn.LayerNorm(n_bio)
        self.lin_skip = Linear(n_bio, 1)
        self.mlp = torch.nn.Sequential(
            Linear(n_bio, hidden),
            torch.nn.LeakyReLU(0.1),
            torch.nn.Dropout(dropout),
            Linear(hidden, 1),
        )
        torch.nn.init.zeros_(self.lin_skip.weight)
        torch.nn.init.zeros_(self.lin_skip.bias)
        torch.nn.init.zeros_(self.mlp[-1].weight)
        torch.nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, bio, return_hidden=False):
        x = self.norm(bio)
        h = self.mlp[1](self.mlp[0](x))
        out = (self.lin_skip(x) + self.mlp[3](self.mlp[2](h))).view(-1)
        return (out, h) if return_hidden else out


class PairContextModulator(torch.nn.Module):
    """CIDER-inspired per-pair support + BioBridge context modulator (exact identity at init)."""

    def __init__(self, ctx_dim, out_dim, hidden=64, dropout=0.1):
        super().__init__()
        self.norm = torch.nn.LayerNorm(ctx_dim)
        self.net = torch.nn.Sequential(
            Linear(ctx_dim, hidden),
            torch.nn.LeakyReLU(0.1),
            torch.nn.Dropout(dropout),
            Linear(hidden, out_dim),
        )
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)

    def forward(self, ctx):
        return self.net(self.norm(ctx))


class BioTopoMDA(torch.nn.Module):
    def __init__(self, graph, ps, n_qis, n_ease, cfg, mae_state=None, n_bio=0):
        super().__init__()
        off = set(cfg.ablate.split(",")) if cfg.ablate else set()
        # Project invariant: query-edge message passing is permanently disabled.
        self.m1 = False
        self.qmp_on = False
        self.sp_on = "sp" not in off
        self.ease_on = "ease" not in off
        self.qis_on = "qis" not in off
        self.encoder = QueryHollowEncoder(graph, cfg.hidden, cfg.layers)
        if cfg.mae in ("ft", "ftz"):
            assert mae_state is not None, "cfg.mae=ft needs a pretrained state dict"
            if cfg.mae_transfer == "legacy":
                self.encoder.original.load_state_dict(mae_state)
        d = 2 * cfg.hidden
        self.ncn_lin = torch.nn.ModuleList([Linear(cfg.hidden, w) for w in ps.ncn_widths(cfg)]) if self.sp_on else None
        if self.sp_on:
            d += sum(ps.ncn_widths(cfg))
        self.pc = torch.nn.Sequential(Linear(n_qis, cfg.hidden), torch.nn.LeakyReLU(0.1),
                                      Linear(cfg.hidden, cfg.hidden)) if self.qis_on else None
        if self.qis_on:
            d += cfg.hidden
        self.eb = torch.nn.BatchNorm1d(n_ease) if (cfg.ease_norm == "bn" and self.ease_on) else None
        self.em = torch.nn.Sequential(Linear(n_ease, cfg.hidden), torch.nn.LeakyReLU(0.1),
                                      Linear(cfg.hidden, cfg.hidden)) if self.ease_on else None
        if self.ease_on:
            d += cfg.hidden
        self.widths = [cfg.hidden, cfg.hidden]
        if self.sp_on:
            self.widths += ps.ncn_widths(cfg)
        if self.qis_on:
            self.widths.append(cfg.hidden)
        if self.ease_on:
            self.widths.append(cfg.hidden)
        self.cfg = cfg
        self.mp = None
        if cfg.metapath == "lnc" and ps.has_lnc:
            self.mp = torch.nn.Sequential(Linear(cfg.hidden + 1, cfg.hidden), torch.nn.LeakyReLU(0.1),
                                          Linear(cfg.hidden, cfg.hidden))
            self.widths.append(cfg.hidden)
            d += cfg.hidden
        self.enc2 = None
        bio_mode = getattr(cfg, "biobridge", "none")
        self.bio_mode = bio_mode
        self.bio_on = (bio_mode in ("on", "shuffled")) and n_bio > 0
        self.bio_res_on = (bio_mode in ("res", "res_shuffled")) and n_bio > 0
        self.bio_bn = torch.nn.BatchNorm1d(n_bio) if self.bio_on else None
        self.bio_mlp = torch.nn.Sequential(
            Linear(n_bio, cfg.hidden), torch.nn.LeakyReLU(0.1), Linear(cfg.hidden, cfg.hidden)
        ) if self.bio_on else None
        if self.bio_on:
            self.widths.append(cfg.hidden)
            d += cfg.hidden
        self.bio_res_head = None
        if cfg.mae in ("z", "qncn", "ftz"):
            assert mae_state is not None, f"cfg.mae={cfg.mae} needs a pretrained state dict"
            self.enc2 = QueryHollowEncoder(graph, cfg.hidden, cfg.layers)
            self.enc2.original.load_state_dict(mae_state)
            for p in self.enc2.parameters():
                p.requires_grad_(False)
            self.enc2.eval()
            if cfg.mae in ("z", "ftz"):
                self.z_lin = torch.nn.ModuleList([Linear(cfg.hidden, w) for w in ps.ncn_widths(cfg)])
                self.widths += ps.ncn_widths(cfg)
                d += sum(ps.ncn_widths(cfg))
        self.fusion = cfg.fusion
        assert cfg.fusion in ("concat", "gate_s", "se", "attn_cat", "moe", "bilin"), cfg.fusion
        if cfg.fusion == "attn_cat":
            d += cfg.hidden
        self.lin1 = Linear(d, 2 * cfg.hidden)
        self.lin2 = Linear(2 * cfg.hidden, cfg.hidden)
        self.lin3 = Linear(cfg.hidden, 1)
        # fusion extras are created after the released head so ``concat`` keeps
        # its initialisation stream (and therefore its baseline numbers)
        if cfg.fusion == "gate_s":
            self.gate = torch.nn.Parameter(torch.zeros(len(self.widths)))
        elif cfg.fusion == "se":
            self.se = torch.nn.ModuleList([ChannelGate(w) for w in self.widths])
        elif cfg.fusion == "attn_cat":
            self.attn = ChannelAttention(self.widths, cfg.hidden)
        elif cfg.fusion == "moe":
            self.experts = torch.nn.ModuleList([Expert(w, cfg.hidden // 2) for w in self.widths])
            self.mixer = ChannelAttention(self.widths, cfg.hidden)
            self.alpha = torch.nn.Parameter(torch.zeros(1))
        elif cfg.fusion == "bilin":
            self.ub = Linear(cfg.hidden, 64)
            self.vb = Linear(cfg.hidden, 64)
            self.beta = torch.nn.Parameter(torch.zeros(1))
        # Created after lin1/lin2/lin3 so backbone initialization stream is bitwise preserved!
        if self.bio_res_on:
            self.bio_res_head = BioBridgeResidualHead(n_bio, hidden=64, dropout=0.2)
        self.pair_mod = getattr(cfg, "pair_mod", "none")
        assert self.pair_mod in ("none", "gate", "film"), self.pair_mod
        self.pair_mod_net = None
        if self.pair_mod != "none":
            ctx_dim = (n_bio if (self.bio_res_on or self.bio_on) else 0) \
                + (n_ease if self.ease_on else 0) \
                + (len(ps.ncn_widths(cfg)) if self.sp_on else 0)
            assert ctx_dim > 0, "pair_mod requires at least one active context source"
            out_dim = (len(self.widths) + (1 if self.bio_res_on else 0)) if self.pair_mod == "gate" \
                else (2 * cfg.hidden + (1 if self.bio_res_on else 0))
            self.pair_mod_net = PairContextModulator(ctx_dim, out_dim, hidden=64, dropout=0.1)
        # Optional literature-screen mechanisms (created last so default RNG stream is bitwise preserved)
        self.bias_sep = bool(getattr(cfg, "bias_sep", False))
        self.pop_bias = PopularityBias(
            graph["miRNA"].num_nodes, graph["drug"].num_nodes,
            deg_only=bool(getattr(cfg, "bias_deg_only", False)),
        ) if self.bias_sep else None
        self.grl_weight = float(getattr(cfg, "grl_weight", 0.0))
        self.deg_disc = DegreeDiscriminator(cfg.hidden, hidden=64) if self.grl_weight > 0 else None
        self.nongnn_het = bool(getattr(cfg, "nongnn_het", False))
        self.nongnn_head = NonGNNHetHead(
            graph["miRNA"].x.shape[1], graph["drug"].x.shape[1], n_topo=10, rank=64, dropout=0.2,
            topo_only=bool(getattr(cfg, "nongnn_topo_only", False)),
        ) if self.nongnn_het else None

    def set_target_edges(self, edges):
        """Reinstall the target relation (used by train-time edge dropout)."""
        idx = edges.t()
        n_mir = self.encoder.graph["miRNA"].num_nodes
        n_drug = self.encoder.graph["drug"].num_nodes
        vals = torch.ones(edges.shape[0], device=edges.device)
        self.encoder.adj[("miRNA", "MiDrug", "drug")] = torch.sparse_coo_tensor(
            idx.flip(0), vals, (n_drug, n_mir)).coalesce()
        self.encoder.adj[("drug", "rev_MiDrug", "miRNA")] = torch.sparse_coo_tensor(
            idx, vals, (n_mir, n_drug)).coalesce()
        if self.enc2 is not None:
            self.enc2.adj[("miRNA", "MiDrug", "drug")] = torch.sparse_coo_tensor(
                idx.flip(0), vals, (n_drug, n_mir)).coalesce()
            self.enc2.adj[("drug", "rev_MiDrug", "miRNA")] = torch.sparse_coo_tensor(
                idx, vals, (n_mir, n_drug)).coalesce()

    def train(self, mode=True):
        super().train(mode)
        if self.enc2 is not None:
            self.enc2.eval()
        return self

    def forward(self, eli, ps, qis, ease, dense, use_qmp=None, return_endpoints=False,
                return_parts=False, return_aux=False, bio=None, deg_feats=None, nongnn_topo=None):
        if use_qmp:
            raise ValueError("QMP is permanently disabled; m1 must remain False")
        qmp_eff = False
        r, d = eli
        xr, xd, Sr1, Sd1, A = dense
        zr, zd, zlnc = self.encoder.forward_dense(xr, xd, Sr1, Sd1, A)
        zm, zdd, corr = zr[r], zd[d], None
        z = {"miRNA": zr, "drug": zd}
        zp, corp = z, corr
        if self.enc2 is not None:
            zr2, zd2, zl2 = self.enc2.forward_dense(xr, xd, Sr1, Sd1, A)
            zp, corp = {"miRNA": zr2, "drug": zd2}, None
        base_m, base_d = (zm, zdd) if qmp_eff else (zr[r], zd[d])
        corr_used = corp if qmp_eff else None
        parts = [base_m, base_d]
        sp_raw = None
        if self.sp_on:
            sp_raw = ps.qncn(r, d, zp, corr_used)
            parts += [lin(e) for lin, e in zip(self.ncn_lin, sp_raw)]
        if self.qis_on:
            parts.append(self.pc(qis))
        ease_in = None
        if self.ease_on:
            ease_in = self.eb(ease) if self.eb is not None else ease
            parts.append(self.em(ease_in))
        if self.mp is not None:
            parts.append(self.mp(ps.lnc(r, d, zlnc, corr)))
        if self.bio_on:
            assert bio is not None, "BioBridge channel is enabled but bio tensor was not provided"
            parts.append(self.bio_mlp(self.bio_bn(bio)))
        if self.enc2 is not None and self.cfg.mae in ("z", "ftz"):
            parts += [lin(e) for lin, e in zip(self.z_lin, ps.qncn(r, d, zp, corp))]
        mod_out = None
        if self.pair_mod_net is not None:
            ctx_bits = []
            if self.bio_res_on or self.bio_on:
                assert bio is not None, "pair_mod expects bio tensor when BioBridge is enabled"
                ctx_bits.append(bio)
            if self.ease_on:
                ctx_bits.append(ease_in.detach())
            if self.sp_on:
                sp_norms = torch.stack([torch.log1p(e.detach().norm(dim=-1)) for e in sp_raw], dim=-1)
                ctx_bits.append(sp_norms)
            mod_out = self.pair_mod_net(torch.cat(ctx_bits, dim=-1))
        if self.pair_mod == "gate":
            g = 2.0 * torch.sigmoid(mod_out[:, :len(parts)])
            parts = [p * g[:, i:i + 1] for i, p in enumerate(parts)]
        extra = None
        if self.fusion == "concat":
            h = torch.cat(parts, -1)
        elif self.fusion == "gate_s":
            g = 2.0 * torch.sigmoid(self.gate)
            h = torch.cat([p * g[i] for i, p in enumerate(parts)], -1)
        elif self.fusion == "se":
            h = torch.cat([m(p) for m, p in zip(self.se, parts)], -1)
        elif self.fusion == "attn_cat":
            fused, _ = self.attn(parts)
            h = torch.cat([fused] + parts, -1)
        elif self.fusion == "moe":
            _, a = self.mixer(parts)
            h = torch.cat(parts, -1)
            extra = torch.tanh(self.alpha) * sum(a[:, i] * m(p)
                                                  for i, (m, p) in enumerate(zip(self.experts, parts)))
        else:  # bilin
            h = torch.cat(parts, -1)
            extra = self.beta * (self.ub(zm) * self.vb(zdd)).sum(1)
        h = F.leaky_relu(self.lin1(h), 0.1)
        h = F.leaky_relu(self.lin2(h), 0.1)
        if self.pair_mod == "film":
            H = h.shape[1]
            gamma = mod_out[:, :H]
            beta = mod_out[:, H:2 * H]
            h = h * (1.0 + torch.tanh(gamma)) + beta
        main_out = self.lin3(h).view(-1)
        main_out = main_out if extra is None else main_out + extra
        interaction_out = main_out
        bias_out = None
        if self.pop_bias is not None:
            assert deg_feats is not None, "bias_sep requires deg_feats=(z_dm, z_dd)"
            bias_out = self.pop_bias(r, d, deg_feats[0], deg_feats[1])
            main_out = interaction_out + bias_out
        bio_out, bio_h = None, None
        if self.bio_res_on:
            assert bio is not None, "BioBridge residual head is enabled but bio tensor was not provided"
            bio_out, bio_h = self.bio_res_head(bio, return_hidden=True)
            if self.pair_mod != "none":
                g_bio = 2.0 * torch.sigmoid(mod_out[:, -1])
                bio_out = bio_out * g_bio
            out = main_out + bio_out
        else:
            out = main_out
        nongnn_out = None
        if self.nongnn_head is not None:
            assert nongnn_topo is not None, "nongnn_het requires nongnn_topo tensor"
            nongnn_out = self.nongnn_head(xr[r], xd[d], nongnn_topo)
            out = out + nongnn_out
        if return_aux:
            return out, {
                "main_out": main_out, "interaction_out": interaction_out, "bias_out": bias_out,
                "bio_out": bio_out, "bio_h": bio_h, "nongnn_out": nongnn_out, "h": h, "parts": parts,
            }
        if return_parts:
            return out, parts
        return (out, torch.cat(parts[:2], -1)) if return_endpoints else out
