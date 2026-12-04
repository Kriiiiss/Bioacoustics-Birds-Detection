"""Frame-level targets, loss and Unknown score for the frame runs (--frame_w > 0 in run_v.py and run_replica.py).

Both CNNs (ImprovedBirdCNN, SlimCNN) keep 31 time frames before they pool over time: four 2x2 average pools take
the 500 mel frames (10 ms hop, STFT centred, so mel frame i sits at i * 10 ms) to 250, 125, 62, 31. Output frame j
covers mel frames 16j..16j+15, i.e. 160 ms; the last 4 mel frames (40 ms) are dropped. The frame runs train a
score per output frame against the call boxes in <dataset>_calls.csv (make_calls.py) and score Unknown per frame.

Targets of output frame j (any overlap: a call that covers any mel frame of the window counts):
  known species c     1 if a counted call of c covers the window
  Unknown (m*)        1 if a counted call of a train-unknown species covers the window
  count level k (v*)  1 if counted calls of >= k distinct species cover the window
Masked (left out of the frame loss):
  - windows covered by a call that is not behind the clip labels: calls below the clip-labelling overlap rule
    (uncounted), calls of dev/test-unknown species (in train clips they are all uncounted) and HSN's
    unidentified "????" calls. Such a window is masked for every output the call could change: its own species
    (any known species for "????"), Unknown for unknown or unidentified species, and every count level not
    already reached by counted calls;
  - windows at least half hidden by the augmentation's time masks.
Frame targets follow the augmentation's cyclic time shift and are combined (union) when two clips are mixed.
Clip-level Unknown score of a frame run: max over the 31 frames of the frame Unknown probability (m*), or of
the V score max_k P'(>=k) * (1 - k-th highest known probability) computed per frame (v*).
"""
import csv, math, os

import numpy as np
import torch
import torch.nn.functional as F

T_IN, POOL = 500, 16
T_OUT = T_IN // POOL  # 31 output frames of 160 ms


def calls_path(data_dir, birdset_dir, dataset):
    """<dataset>_calls.csv: next to the label files if present there, else in birdset/<DATASET>/ of this folder."""
    for d in (data_dir, os.path.join(birdset_dir, dataset.upper())):
        p = os.path.join(d, f"{dataset}_calls.csv")
        if os.path.exists(p):
            return p
    raise SystemExit(f"{dataset}_calls.csv not found in {data_dir} or {birdset_dir}/{dataset.upper()}; "
                     "it is made by make_calls.py")


class FrameTargets:
    """Call boxes of the train clips, rasterised per batch.  mode: 0 = known + Unknown (m*), K >= 1 = known + K
    count levels (v*). Channels of the rasters: known species (NK), train-unknown species, then one channel for
    dev/test-unknown species and one for unidentified calls."""

    def __init__(self, clip_ids, path, known, train_unknown, mode):
        self.NK, self.mode = len(known), mode
        ch = {s: i for i, s in enumerate(list(known) + list(train_unknown))}
        self.NL = len(ch)                 # label channels: known + train-unknown
        self.C = self.NL + 2              # + held-out (dev/test unknown) + unidentified
        pos_of = {c: i for i, c in enumerate(clip_ids)}
        calls = []
        for r in csv.DictReader(open(path)):
            i = pos_of.get(r["clip_id"])
            if i is None:
                continue
            c = ch.get(r["species"], self.NL + 1 if r["role"] == "unidentified" else self.NL)
            s = min(math.floor(float(r["start_s"]) * 100 + 1e-6), T_IN - 1)
            e = min(max(s + 1, math.ceil(float(r["end_s"]) * 100 - 1e-6)), T_IN)
            calls.append((i, c, s, e, r["counted"] == "1" and c < self.NL))
        calls.sort()
        t = torch.tensor([cl[:4] for cl in calls], dtype=torch.long).reshape(-1, 4)
        self.clip, self.ch, self.s, self.e = t[:, 0], t[:, 1], t[:, 2], t[:, 3]
        self.pos = torch.tensor([cl[4] for cl in calls], dtype=torch.bool)
        self.off = torch.zeros(len(clip_ids) + 1, dtype=torch.long)
        self.off[1:] = torch.bincount(self.clip, minlength=len(clip_ids)).cumsum(0)
        self.n_calls, self.n_counted = len(calls), int(self.pos.sum())

    def raster(self, idx):
        """idx (B,) train positions -> pos, unc: (B, C, 500) bool on the CPU, per mel frame: covered by a counted
        call (pos) or by a call that is not behind the labels (unc)."""
        idx = torch.as_tensor(idx, dtype=torch.long).cpu()
        B = len(idx)
        pos = torch.zeros(B * self.C, T_IN)
        unc = torch.zeros(B * self.C, T_IN)
        a, n = self.off[idx], self.off[idx + 1] - self.off[idx]
        tot = int(n.sum())
        if tot:
            bi = torch.repeat_interleave(torch.arange(B), n)
            ci = torch.repeat_interleave(a - (n.cumsum(0) - n), n) + torch.arange(tot)  # call ids, clip by clip
            f = torch.arange(T_IN)[None, :]
            inside = ((f >= self.s[ci, None]) & (f < self.e[ci, None])).float()
            row, p = bi * self.C + self.ch[ci], self.pos[ci]
            pos.index_add_(0, row[p], inside[p])
            unc.index_add_(0, row[~p], inside[~p])
        return pos.view(B, self.C, T_IN) > 0, unc.view(B, self.C, T_IN) > 0

    def targets(self, pos, unc, shift=None, tkeep=None):
        """pos, unc (B, C, 500) on the device; shift (B, 1) and tkeep (B, 500) from augment(..., info=True), or None
        without augmentation -> target (float), valid (bool): (B, NK + A, 31); A = 1 (Unknown) or K."""
        B, dev = pos.shape[0], pos.device
        if shift is not None:  # the same cyclic shift as the input: new frame t = old frame (t - shift) mod T
            ti = ((torch.arange(T_IN, device=dev)[None, :] - shift) % T_IN)[:, None, :].expand(B, self.C, T_IN)
            pos, unc = pos.gather(2, ti), unc.gather(2, ti)
        P = pos[..., :T_OUT * POOL].reshape(B, self.C, T_OUT, POOL).any(-1)
        U = unc[..., :T_OUT * POOL].reshape(B, self.C, T_OUT, POOL).any(-1)
        if tkeep is None:
            vis = torch.ones(B, 1, T_OUT, dtype=torch.bool, device=dev)
        else:
            vis = (tkeep[:, :T_OUT * POOL].reshape(B, T_OUT, POOL).float().mean(-1) > 0.5)[:, None, :]
        NK, NL = self.NK, self.NL
        tk = P[:, :NK]
        vk = (tk | ~(U[:, :NK] | U[:, NL + 1:NL + 2])) & vis   # "????" could be any known species
        if self.mode == 0:
            ta = P[:, NK:NL].any(1, keepdim=True)
            va = (ta | ~U[:, NK:].any(1, keepdim=True)) & vis
        else:
            n = P[:, :NL].sum(1)  # distinct species with a counted call in the window
            ta = torch.stack([n >= k for k in range(1, self.mode + 1)], 1)
            va = (ta | ~U.any(1, keepdim=True)) & vis
        return torch.cat([tk, ta], 1).float(), torch.cat([vk, va], 1)


def frame_loss(scores, target, valid, nk):
    """Masked BCE on the frame logits (B, NK + A, 31): mean over valid known entries + mean over valid aux entries
    (the same split as the clip loss)."""
    l = F.binary_cross_entropy_with_logits(scores.float(), target, reduction="none") * valid
    v = valid.float()
    return (l[:, :nk].sum() / v[:, :nk].sum().clamp(min=1)) + (l[:, nk:].sum() / v[:, nk:].sum().clamp(min=1))


def frame_unknown(scores, nk, k):
    """Frame logits (B, NK + A, T) -> clip Unknown probability (B,): max over frames of the frame Unknown
    probability (k = 0) or of the V score max_j P'(>=j) * (1 - j-th highest known probability) (k = K)."""
    p = torch.sigmoid(scores.float())
    if k == 0:
        return p[:, nk].amax(-1)
    pc = torch.cummin(p[:, nk:nk + k], dim=1).values           # (B, K, T), monotone in the count level
    kth = p[:, :nk].topk(k, dim=1).values                       # (B, K, T): j-th highest known probability
    return (pc * (1 - kth)).amax(1).amax(-1)


def auroc(pos, neg):
    """Mann-Whitney AUROC with average ranks for ties; None if a side is empty."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return None
    _, inv, cnt = np.unique(np.concatenate([pos, neg]), return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def unknown_summary(types, u, s, ap_fn):
    """AP and AUROCs of an Unknown score s against the Unknown truth u, overall and by clip type."""
    types, u, s = np.asarray(types), np.asarray(u).astype(int), np.asarray(s, float)
    return {"ap": float(ap_fn(u, s)) if u.sum() else None, "auroc": auroc(s[u == 1], s[u == 0]),
            "auroc_E4_vs_E2": auroc(s[types == "E4"], s[types == "E2"]),
            "auroc_E3_vs_E1": auroc(s[types == "E3"], s[types == "E1"]),
            "auroc_E3_vs_empty": auroc(s[types == "E3"], s[types == "empty"])}
