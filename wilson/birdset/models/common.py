"""Shared pieces for M1 / M2 / M4: dataset config, data loading, the CNN, and metrics."""
import csv, json, os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# Floor on the per-band std, as in <dataset>/scripts/make_norm_stats.py (already applied in norm_stats.json;
# repeated here so older stats files are safe too). Only HSN's near-silent top two mel bands are affected.
STD_FLOOR = 0.45

# Per-dataset files. `group` is the unit used for bootstrap confidence intervals.
DATASETS = {
    "UHH": {"dir": "UHH", "prefix": "uhh", "group": "session"},
    "ACAD": {"dir": "ACAD", "prefix": "acad", "group": "recording"},
}


def dataset_config(name, mel_dir=None):
    cfg = dict(DATASETS[name])
    base = os.path.join(ROOT, cfg["dir"])
    cfg["base"] = base
    cfg["known"] = json.load(open(os.path.join(base, "species_split.json")))["known"]
    st = json.load(open(os.path.join(base, "norm_stats.json")))
    cfg["band_mean"] = np.array(st["band_mean"], dtype=np.float32)[:, None]
    cfg["band_std"] = np.maximum(np.array(st["band_std"], dtype=np.float32), STD_FLOOR)[:, None]
    if mel_dir is None:  # first existing folder among the names we have used
        names = [f"{cfg['dir']}_mels_m1", "mels_m1", f"{cfg['dir']} mels", "mels"]
        found = [os.path.join(base, "data", n) for n in names if os.path.isdir(os.path.join(base, "data", n))]
        if not found:
            raise FileNotFoundError(f"No spectrogram folder in {os.path.join(base, 'data')}; pass --mel_dir")
        mel_dir = found[0]
    cfg["mel_dir"] = mel_dir
    return cfg


def read_rows(cfg, split_file):
    """split_file: 'm1_train', 'dev' or 'test' -> rows of <prefix>_<split_file>.csv"""
    return list(csv.DictReader(open(os.path.join(cfg["base"], f"{cfg['prefix']}_{split_file}.csv"))))


class ClipDataset(Dataset):
    """Returns (log-mel 1x128x500 normalised, known 0/1 vector, unknown 0/1)."""

    def __init__(self, rows, cfg, augment=False, seed=0):
        self.rows, self.cfg, self.augment = rows, cfg, augment
        self.y_known = np.array([[float(r[k]) for k in cfg["known"]] for r in rows], dtype=np.float32)
        self.y_unk = np.array([[float(r["unknown"])] for r in rows], dtype=np.float32)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        x = np.load(os.path.join(self.cfg["mel_dir"], self.rows[i]["clip_id"] + ".npy")).astype(np.float32)
        if self.augment:
            x = x + self.rng.uniform(-1.0, 1.0)                       # volume change (log-power offset)
            x = np.roll(x, self.rng.integers(0, x.shape[1]), axis=1)  # random time shift
        x = (x - self.cfg["band_mean"]) / self.cfg["band_std"]
        if self.augment:                                              # SpecAugment: 2 time + 2 freq masks
            for _ in range(2):
                w = self.rng.integers(0, 41)
                t = self.rng.integers(0, x.shape[1] - w + 1)
                x[:, t:t + w] = 0.0
                h = self.rng.integers(0, 13)
                f = self.rng.integers(0, x.shape[0] - h + 1)
                x[f:f + h, :] = 0.0
        return torch.from_numpy(x[None]), torch.from_numpy(self.y_known[i]), torch.from_numpy(self.y_unk[i])


def conv_block(c_in, c_out, n_convs=2):
    layers = []
    for j in range(n_convs):
        layers += [nn.Conv2d(c_in if j == 0 else c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU()]
    return nn.Sequential(*layers, nn.AvgPool2d(2))


class SlimCNN(nn.Module):
    """Compact CNN (1.09M params): 4 conv blocks, max+mean pooling over time,
    a known-species head and a separate unknown head (independent sigmoids)."""

    def __init__(self, n_known, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(conv_block(1, 16, 1), conv_block(16, 32), conv_block(32, 128), conv_block(128, 256))
        self.dropout = nn.Dropout(dropout)
        self.known_head = nn.Linear(256, n_known)
        self.unknown_head = nn.Linear(256, 1)

    def embed(self, x):
        h = self.features(x).mean(2)              # mean over frequency -> (B, 256, T)
        return h.max(2).values + h.mean(2)        # max + mean over time -> (B, 256)

    def forward(self, x):
        e = self.dropout(self.embed(x))
        return self.known_head(e), self.unknown_head(e)


# ---------------------------------------------------------------- metrics

def average_precision(y, s):
    """AP for one class (numpy). Returns nan if there are no positives."""
    y = np.asarray(y)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-np.asarray(s), kind="stable")
    y = y[order]
    hits = np.cumsum(y)
    precision = hits / np.arange(1, len(y) + 1)
    return float((precision * y).sum() / y.sum())


def macro_ap(Y, S):
    aps = [average_precision(Y[:, k], S[:, k]) for k in range(Y.shape[1])]
    return float(np.nanmean(aps)), aps


def best_f1_threshold(y, s):
    """Threshold on score s that maximises F1 for labels y (used on dev)."""
    y = np.asarray(y)
    if y.sum() == 0:
        return 0.5
    order = np.argsort(-s)
    ys, ss = y[order], s[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    f1 = 2 * tp / (tp + fp + y.sum())
    i = int(np.argmax(f1))
    return float(ss[i])
