"""
models.py -- Tier 0 / Tier 1 temporal encoders + legacy ablation-reference encoders
for Bridge Cascade Graphs. FEAT_DIM=18 edge feature vector: src-platform onehot(4) +
dst-platform onehot(4) + s1-s4(4) + phase onehot(5) + log1p(dt_hours)(1).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FEAT_DIM = 18
HID = 48


class TimeEncode(nn.Module):
    """Time2Vec-style functional time encoding (per Xu et al. TGAT; used by GraphMixer too)."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.w = nn.Parameter(torch.from_numpy(1 / 10 ** np.linspace(0, 9, dim)).float())
        self.b = nn.Parameter(torch.zeros(dim))

    def forward(self, t):
        t = t.unsqueeze(-1)
        return torch.cos(t * self.w + self.b)


class Tier0GraphMixer(nn.Module):
    """GraphMixer-style: MLP-Mixer over a fixed causal window of the K most recent edges,
    no recurrent memory. Token-mixing across the edge axis, channel-mixing across features.
    Mandatory floor per outline S6.2: any Tier-1/Tier-2 model must beat this to justify itself."""
    def __init__(self, feat_dim=FEAT_DIM, hid=HID, window=16):
        super().__init__()
        self.window = window
        self.time_enc = TimeEncode(hid // 2)
        self.in_proj = nn.Linear(feat_dim + hid // 2, hid)
        self.token_mix = nn.Sequential(nn.Linear(window, window), nn.GELU(), nn.Linear(window, window))
        self.token_norm = nn.LayerNorm(hid)
        self.channel_mix = nn.Sequential(nn.Linear(hid, hid*2), nn.GELU(), nn.Linear(hid*2, hid))
        self.channel_norm = nn.LayerNorm(hid)
        self.out_dim = hid

    def forward(self, feats, hours, mask):
        B, T, _ = feats.shape
        te = self.time_enc(hours)
        x = self.in_proj(torch.cat([feats, te], dim=-1))
        x = x * mask.unsqueeze(-1).float()

        pad = torch.zeros(B, self.window - 1, x.shape[-1], device=x.device)
        x_padded = torch.cat([pad, x], dim=1)
        states = []
        for i in range(T):
            win = x_padded[:, i:i+self.window, :]
            wt = win.transpose(1, 2)
            wt = wt + self.token_mix(wt)
            wt = self.token_norm(wt.transpose(1, 2))
            wt = wt + self.channel_mix(wt)
            wt = self.channel_norm(wt)
            states.append(wt.mean(dim=1))
        return torch.stack(states, dim=1)


class Tier1FreqTransformer(nn.Module):
    """Frequency-enhanced (learnable Fourier features over inter-edge delta-t, FreeDyG-style)
    + causal Transformer encoder over the bridge-edge stream, with a lightweight per-event
    running state (GRU) carried across hops. This is the paper's primary proposed model."""
    def __init__(self, feat_dim=FEAT_DIM, hid=HID, n_heads=4, n_layers=2):
        super().__init__()
        self.hid = hid
        self.time_enc = TimeEncode(hid // 4)
        self.freq_w = nn.Parameter(torch.randn(hid // 4) * 0.5)
        self.freq_b = nn.Parameter(torch.zeros(hid // 4))
        self.in_proj = nn.Linear(feat_dim + hid // 4 + hid // 4, hid)
        enc_layer = nn.TransformerEncoderLayer(d_model=hid, nhead=n_heads, dim_feedforward=hid*2,
                                                dropout=0.1, batch_first=True, activation="gelu")
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.state_update = nn.GRUCell(hid, hid)
        self.out_dim = hid

    def freq_encode(self, dt):
        x = torch.log1p(dt.clamp(min=0)).unsqueeze(-1)
        return torch.sin(x * self.freq_w + self.freq_b)

    def forward(self, feats, hours, mask):
        B, T, _ = feats.shape
        te = self.time_enc(hours)
        dt = feats[..., 17]  # log1p(dt_hours) stored at feature index 17
        dt_raw = torch.expm1(dt)
        fe = self.freq_encode(dt_raw)
        x = self.in_proj(torch.cat([feats, te, fe], dim=-1))

        causal_mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        key_padding_mask = ~mask
        h = self.transformer(x, mask=causal_mask, src_key_padding_mask=key_padding_mask)
        h = torch.nan_to_num(h, nan=0.0)

        state = torch.zeros(B, self.hid, device=x.device)
        states = []
        for i in range(T):
            state = self.state_update(h[:, i, :], state)
            states.append(state)
        return torch.stack(states, dim=1)


class Tier1NoTimeAblation(nn.Module):
    """Ablation of Tier1FreqTransformer: same architecture but time-encoding and frequency
    features are zeroed and the log1p(dt) edge feature is masked -- isolates the contribution
    of time-awareness (outline S8 ablation (a))."""
    def __init__(self, feat_dim=FEAT_DIM, hid=HID, n_heads=4, n_layers=2):
        super().__init__()
        self.hid = hid
        self.zero_te_dim = hid // 4
        self.zero_fe_dim = hid // 4
        self.in_proj = nn.Linear(feat_dim + hid // 4 + hid // 4, hid)
        enc_layer = nn.TransformerEncoderLayer(d_model=hid, nhead=n_heads, dim_feedforward=hid*2,
                                                dropout=0.1, batch_first=True, activation="gelu")
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.state_update = nn.GRUCell(hid, hid)
        self.out_dim = hid

    def forward(self, feats, hours, mask):
        B, T, _ = feats.shape
        zte = torch.zeros(B, T, self.zero_te_dim, device=feats.device)
        zfe = torch.zeros(B, T, self.zero_fe_dim, device=feats.device)
        feats_notime = feats.clone()
        feats_notime[..., 17] = 0.0
        x = self.in_proj(torch.cat([feats_notime, zte, zfe], dim=-1))
        causal_mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        key_padding_mask = ~mask
        h = self.transformer(x, mask=causal_mask, src_key_padding_mask=key_padding_mask)
        h = torch.nan_to_num(h, nan=0.0)
        state = torch.zeros(B, self.hid, device=x.device)
        states = []
        for i in range(T):
            state = self.state_update(h[:, i, :], state)
            states.append(state)
        return torch.stack(states, dim=1)


class StaticGraphSAGE(nn.Module):
    """No temporal/frequency encoding -- static causal mean-aggregator over edges observed so
    far. Legacy-architecture ablation reference per outline S6.5(b), not the primary model."""
    def __init__(self, feat_dim=FEAT_DIM, hid=HID):
        super().__init__()
        self.proj = nn.Linear(feat_dim, hid)
        self.agg = nn.Linear(hid, hid)
        self.out_dim = hid

    def forward(self, feats, hours, mask):
        B, T, _ = feats.shape
        x = F.relu(self.proj(feats)) * mask.unsqueeze(-1).float()
        cummean = torch.cumsum(x, dim=1) / torch.clamp(torch.cumsum(mask.float(), dim=1), min=1).unsqueeze(-1)
        return F.relu(self.agg(cummean))


class TGNLiteMemory(nn.Module):
    """Legacy TGN-style RNN memory module updated per incoming edge (Rossi et al. 2020),
    demoted to ablation-only reference per outline S6.2 point 4 / S6.5(b)."""
    def __init__(self, feat_dim=FEAT_DIM, hid=HID):
        super().__init__()
        self.time_enc = TimeEncode(hid // 2)
        self.in_proj = nn.Linear(feat_dim + hid // 2, hid)
        self.memory_cell = nn.GRUCell(hid, hid)
        self.out_dim = hid

    def forward(self, feats, hours, mask):
        B, T, _ = feats.shape
        te = self.time_enc(hours)
        x = self.in_proj(torch.cat([feats, te], dim=-1))
        mem = torch.zeros(B, x.shape[-1], device=x.device)
        states = []
        for i in range(T):
            mem = self.memory_cell(x[:, i, :], mem)
            states.append(mem)
        return torch.stack(states, dim=1)


class CascadeModel(nn.Module):
    """Three prospective task heads over shared causal states.

    Reach@24h uses the 12h state, next-hop uses the state before each transition,
    and final depth uses the 24h state. Cutoff selection is handled in train_eval.py.
    """
    def __init__(self, encoder, hid=HID):
        super().__init__()
        self.encoder = encoder
        self.hid = hid
        self.reach_head = nn.Linear(hid, 1)
        self.nexthop_head = nn.Linear(hid, 4)
        self.depth_head = nn.Linear(hid, 3)
        self.zero_state = nn.Parameter(torch.zeros(hid))

    def encode(self, feats, hours, mask):
        return self.encoder(feats, hours, mask)

    def state_at(self, states, mask, positions):
        B, T, H = states.shape
        out = torch.zeros(B, H, device=states.device)
        for i in range(B):
            p = positions[i].item()
            out[i] = self.zero_state if p < 0 else states[i, p]
        return out


def ordered_ordinal_logits(raw_logits):
    """Map unconstrained head outputs to decreasing cumulative-threshold logits.

    The first output is the logit for P(depth > 1). The remaining two outputs
    parameterize positive gaps, so the resulting logits (and probabilities) obey
    P(depth > 1) >= P(depth > 2) >= P(depth > 3).
    """
    first = raw_logits[:, :1]
    gaps = F.softplus(raw_logits[:, 1:])
    return torch.cat([first, first - torch.cumsum(gaps, dim=1)], dim=1)


def ordinal_depth_logits_to_probs(raw_logits):
    """Return valid class probabilities for depth classes {1,2,3,4}."""
    probs_gt = torch.sigmoid(ordered_ordinal_logits(raw_logits))
    p1 = 1 - probs_gt[:, 0]
    p2 = probs_gt[:, 0] - probs_gt[:, 1]
    p3 = probs_gt[:, 1] - probs_gt[:, 2]
    p4 = probs_gt[:, 2]
    return torch.stack([p1, p2, p3, p4], dim=1)


def ordinal_loss(raw_logits, target_class):
    thresh_targets = torch.stack([
        (target_class >= 1).float(),
        (target_class >= 2).float(),
        (target_class >= 3).float(),
    ], dim=1)
    return F.binary_cross_entropy_with_logits(
        ordered_ordinal_logits(raw_logits), thresh_targets)
