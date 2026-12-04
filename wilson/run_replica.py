"""Replicate Jing's UHH M1 (Kriiiiss/Bioacoustics-Birds-Detection @ d3bbcba) on our shared data.

Uses Jing's code unchanged from jing_code/: ImprovedBirdCNN (model.py), validation threshold
selection and metrics (metrics.py), and test metrics (evaluate.evaluate_predictions).
Copies Jing's training setup: unweighted BCE (known + unknown), Adam lr 1e-3, batch 16, cosine LR
(T_max = 20), up to 20 epochs, early stopping on validation loss (patience 4), seed 0, the same
augmentation (gain, cyclic shift, 2 time + 2 freq masks), normalization from M1 train clips only.

Differences that cannot be avoided:
  - data = our shared CSVs: M1 train = every UHH train clip with 0 or 1 species (18,830 vs Jing's
    18,820), dev 3,409 (vs 3,402), test 3,188 (same count). Jing's cleaned manifests are not public.
  - augmentation runs batched on the GPU (same distributions, different random draws)
  - device = Intel Arc (xpu); Jing used Apple mps
Also scores the result with our models/evaluate.py, so it is comparable with our M1.

In wilson/ this runs M1 and M1.5 (SlimCNN):
  M1   python run_replica.py --dataset uhh --model slim --train_set m1 --schedule warmup_linear --epochs 40 \
           --full_epochs --clip_grad 5 --out results_uhh_m1_slim_lin40      (train clips with 0 or 1 species)
  M1.5 same with --train_set m2 --out results_uhh_m15_slim_lin40           (all train clips)
  Frame runs (--frame_w 1; SlimCNN only): the same run plus a frame head, a 1x1 convolution on the 31 frames
      (160 ms each) of the frequency-averaged conv features, before SlimCNN's max+mean pooling over time. It is
      trained with a frame-level loss against the call boxes of <dataset>_calls.csv, and Unknown is scored as the
      max over frames of its Unknown output (frames.py). The clip heads and the clip loss are unchanged. Every
      SlimCNN run also reports both Unknown scores (p_unknown_clip, p_unknown_frame; without a frame head, the
      frame score applies the clip heads to each frame); the main one (p_unknown) is the frame score in frame runs.
  EfficientNet-B0 M1.5 (--model effb0; jobs_effnet.txt): the M1.5 run with SlimCNN's conv blocks replaced by the
      EfficientNet-B0 trunk from torchvision with ImageNet weights (class EffNetB0 below); same pooling, heads, data,
      schedule and checkpoint rules. Needs torchvision; the weights (~21 MB) download on first use.
Paths as in run_v.py: code from jing_code/ and birdset/models/, data from $BIRDSET_DATA/<DATASET>/ (default
birdset/ next to this file, or ../Birdset). $TORCH_THREADS sets CPU threads (default 2).

Usage: python run_replica.py [--device auto] [--epochs 20] [--limit N] [--max_batches N] [--out DIR]
"""
import argparse, csv, importlib.util, json, os, sys, time

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
BIRDSET = next(p for p in (os.path.join(HERE, "birdset"), os.path.join(HERE, "..", "Birdset")) if os.path.isdir(p))
DATA_ROOT = os.environ.get("BIRDSET_DATA") or BIRDSET
UHH = os.path.join(DATA_ROOT, "UHH")
sys.path.insert(0, os.path.join(HERE, "jing_code"))
from model import ImprovedBirdCNN  # noqa: E402  (Jing)
from metrics import select_validation_thresholds, calculate_metrics  # noqa: E402  (Jing)
from evaluate import evaluate_predictions  # noqa: E402  (Jing)

sys.path.append(os.path.join(BIRDSET, "models"))
spec = importlib.util.spec_from_file_location("our_evaluate", os.path.join(BIRDSET, "models", "evaluate.py"))
our_evaluate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(our_evaluate)
spec = importlib.util.spec_from_file_location("frames", os.path.join(HERE, "frames.py"))
frames = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frames)

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="auto")
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--patience", type=int, default=4)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--max_batches", type=int, default=None)
ap.add_argument("--model", choices=["improved", "slim", "effb0"], default="improved",
                help="improved = Jing's ImprovedBirdCNN; slim = our SlimCNN (models/common.py); effb0 = EfficientNet-B0 "
                     "trunk (torchvision) with SlimCNN's pooling and heads (class EffNetB0)")
ap.add_argument("--pretrained", choices=["imagenet", "none"], default="imagenet",
                help="effb0 only: start the trunk from torchvision's ImageNet weights (IMAGENET1K_V1) or from random init")
ap.add_argument("--train_set", choices=["m1", "m2"], default="m1",
                help="m1 = train clips with 0 or 1 species; m2 = all train clips (adds multi-species clips)")
ap.add_argument("--weighted", action="store_true",
                help="BCE with pos_weight = negatives/positives per label (known and unknown), from the train set")
ap.add_argument("--full_epochs", action="store_true",
                help="train all --epochs, save every epoch, then test both the val-loss/patience pick and the best-val-AP pick")
ap.add_argument("--std_floor", type=float, default=0.45,
                help="floor on the per-band std used for normalisation, as in the shared norm_stats.json; no effect on "
                     "UHH, stops HSN's near-silent top two bands (std 0.13, 0.34) from reaching z ~70")
ap.add_argument("--clip_grad", type=float, default=None,
                help="clip the gradient norm to this value (safety net; first added for HSN before --std_floor)")
ap.add_argument("--dataset", choices=["uhh", "hsn", "acad"], default="uhh")
ap.add_argument("--out", default=None)
ap.add_argument("--resume", action="store_true",
                help="continue a --full_epochs run from its last ckpt_epXX.pt: exact (optimizer, scheduler, RNG, history) "
                     "for checkpoints written by this version; old weights-only checkpoints restart Adam")
ap.add_argument("--schedule", choices=["cosine", "warmup_linear"], default="cosine",
                help="cosine = CosineAnnealingLR(T_max=epochs) stepped per epoch (shared protocol); warmup_linear = "
                     "per-batch linear warmup over 1 epoch then linear decay to 0")
ap.add_argument("--stop_after_epoch", type=int, default=None,
                help="exit cleanly after saving this epoch (resume testing)")
ap.add_argument("--frame_w", type=float, default=0.0,
                help="frame runs (SlimCNN): weight of the frame-level loss (1 in jobs.txt); 0 = none (see frames.py)")
args = ap.parse_args()
FRAME = args.frame_w > 0
if FRAME and args.model != "slim":
    raise SystemExit("--frame_w is implemented for --model slim only")
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))  # 2 = leave the CPU to other work
if args.out is None:
    args.out = os.path.join(HERE, (f"results_{args.dataset}" if args.model == "improved" else f"results_{args.dataset}_{args.model}")
                            + ("_m2" if args.train_set == "m2" else "") + ("_weighted" if args.weighted else ""))

if args.device == "auto":
    dev = torch.device("cuda" if torch.cuda.is_available() else
                       "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else
                       "mps" if torch.backends.mps.is_available() else "cpu")
else:
    dev = torch.device(args.device)
torch.manual_seed(args.seed)
np.random.seed(args.seed)
os.makedirs(args.out, exist_ok=True)
logf = open(os.path.join(args.out, "log.txt"), "a" if args.resume else "w")


def log(msg):
    print(msg, flush=True)
    logf.write(msg + "\n")
    logf.flush()


DATA = os.path.join(DATA_ROOT, args.dataset.upper())
known = json.load(open(os.path.join(DATA, "species_split.json")))["known"]
all_rows = list(csv.DictReader(open(os.path.join(DATA, f"{args.dataset}_labels.csv"))))
rows = {"train": [r for r in all_rows if r["split"] == "train" and (args.train_set == "m2" or r["n_species"] in ("0", "1"))],
        "dev": [r for r in all_rows if r["split"] == "dev"],
        "test": [r for r in all_rows if r["split"] == "test"]}
if args.limit:
    rng = np.random.default_rng(0)
    rows = {s: [r[i] for i in sorted(rng.choice(len(r), min(args.limit, len(r)), replace=False))] for s, r in rows.items()}
mel_dir = os.path.join(DATA, "data", "mels")

data = {}
for s, rs in rows.items():
    t0 = time.time()
    X = torch.from_numpy(np.stack([np.load(os.path.join(mel_dir, r["clip_id"] + ".npy")) for r in rs]).astype(np.float16))
    Y = torch.tensor([[float(r[k]) for k in known] + [float(r["unknown"])] for r in rs])
    data[s] = (X, Y, [r["eval_type"] for r in rs])
    log(f"loaded {s}: {len(rs)} clips in {time.time() - t0:.0f}s")

# Per-band normalization from M1 train clips only (all frames of all clips), also for M2 (as Jing does)
Xtr = data["train"][0]
m1_idx = torch.tensor([i for i, r in enumerate(rows["train"]) if r["n_species"] in ("0", "1")])
Xn = Xtr[m1_idx]
s1 = torch.zeros(128, dtype=torch.float64)
s2 = torch.zeros(128, dtype=torch.float64)
for i in range(0, len(Xn), 1024):
    b = Xn[i:i + 1024].double()
    s1 += b.sum((0, 2))
    s2 += (b ** 2).sum((0, 2))
nf = len(Xn) * Xn.shape[2]
del Xn
mean_np = (s1 / nf).float()
std_raw = ((s2 / nf - (s1 / nf) ** 2).clamp(min=1e-12).sqrt()).float()
std_np = std_raw.clamp(min=args.std_floor)
json.dump({"source_split": "train (M1: 0 or 1 species)", "n_clips": nf // Xtr.shape[2],
           "band_mean": mean_np.tolist(), "band_std": std_np.tolist(),
           "std_floor": args.std_floor, "band_std_raw": std_raw.tolist()},
          open(os.path.join(args.out, "train_norm_m1.json"), "w"))
mean, std = mean_np.to(dev)[:, None], std_np.to(dev)[:, None]
log(f"device {dev}; train set {args.train_set}: {len(Xtr)} clips ({len(m1_idx)} with 0-1 species), dev {len(rows['dev'])}, test {len(rows['test'])}; "
    f"norm from M1 train: mean of band means {mean_np.mean():.3f}, mean of band stds {std_np.mean():.3f}, "
    f"{int((std_raw < args.std_floor).sum())} band(s) floored at {args.std_floor}")
FT = None
if FRAME:
    FT = frames.FrameTargets([r["clip_id"] for r in rows["train"]], frames.calls_path(DATA, BIRDSET, args.dataset),
                             known, json.load(open(os.path.join(DATA, "species_split.json")))["train_unknown"], 0)
    log(f"frame loss (weight {args.frame_w}): {FT.n_calls} calls in the train clips, {FT.n_counted} behind the "
        f"labels; targets per 160 ms frame for {len(known)} known species + Unknown")


def augment(x, info=False):
    """Jing's augment_batch, batched: gain U(-1,1) in log power (= +gain/std after normalising),
    cyclic time shift, two time masks (<=40 frames) and two frequency masks (<=12 bands) set to 0.
    info=True (frame runs) also returns the shift (B, 1) and the time-mask keep vector (B, T); same random draws."""
    B, F, T = x.shape
    x = x + (torch.rand(B, 1, 1, device=dev) * 2 - 1) / std
    shift = torch.randint(0, T, (B, 1), device=dev)
    x = x.gather(2, ((torch.arange(T, device=dev)[None, :] - shift) % T)[:, None, :].expand(B, F, T))
    keep = torch.ones_like(x, dtype=torch.bool)
    tkeep = torch.ones(B, T, dtype=torch.bool, device=dev) if info else None
    for size, n, axis in ((40, T, 2), (12, F, 1)):
        for _ in range(2):
            w = torch.randint(0, size + 1, (B, 1), device=dev)
            start = (torch.rand(B, 1, device=dev) * (n - w + 1)).floor().long()
            pos = torch.arange(n, device=dev)[None, :]
            m = (pos >= start) & (pos < start + w)
            keep &= ~(m[:, None, :] if axis == 2 else m[:, :, None])
            if info and axis == 2:
                tkeep &= ~m
    return (x * keep, shift, tkeep) if info else x * keep


class EffNetB0(nn.Module):
    """SlimCNN with its four conv blocks replaced by the EfficientNet-B0 trunk (torchvision `features`, 1280 maps at
    1/32 resolution: 4 x 16 for a 128 x 500 log-mel). The first convolution takes the sum of its ImageNet RGB filters,
    which equals feeding the one-channel log-mel to all three channels. Then SlimCNN's pooling and heads: mean over
    frequency, max + mean over time, dropout 0.3, a known-species head and a separate Unknown head."""

    def __init__(self, n_known, pretrained=True, dropout=0.3):
        super().__init__()
        from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
        net = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        c = net.features[0][0]
        conv = nn.Conv2d(1, c.out_channels, c.kernel_size, c.stride, c.padding, bias=False)
        with torch.no_grad():
            conv.weight.copy_(c.weight.sum(1, keepdim=True))
        net.features[0][0] = conv
        self.features = net.features
        self.dropout = nn.Dropout(dropout)
        n = net.classifier[-1].in_features  # 1280
        self.known_head = nn.Linear(n, n_known)
        self.unknown_head = nn.Linear(n, 1)

    def forward(self, x):
        h = self.features(x).mean(2)  # mean over frequency -> (B, 1280, T/32)
        e = self.dropout(h.max(2).values + h.mean(2))
        return self.known_head(e), self.unknown_head(e)


if args.model == "slim":
    from common import SlimCNN  # our model, Birdset/models/common.py
    model = SlimCNN(len(known)).to(dev)
elif args.model == "effb0":
    import torchvision
    model = EffNetB0(len(known), pretrained=args.pretrained == "imagenet").to(dev)
    log(f"EfficientNet-B0 trunk: torchvision {torchvision.__version__}, "
        f"{'ImageNet weights IMAGENET1K_V1' if args.pretrained == 'imagenet' else 'random init'}; "
        f"first conv = sum of the RGB filters")
else:
    model = ImprovedBirdCNN(len(known)).to(dev)
frame_head = None
if FRAME:  # per-frame known + Unknown logits from the 31 frames of the frequency-averaged conv features
    frame_head = nn.Sequential(nn.Dropout(0.3), nn.Conv1d(256, len(known) + 1, 1)).to(dev)
    opt = torch.optim.Adam(list(model.parameters()) + list(frame_head.parameters()), lr=args.lr)
else:
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)


def slim_forward(x):
    """SlimCNN.forward written out (same operations, same clip outputs as model(x)), also returning frame logits
    (B, NK + 1, 31) from the frames before the max+mean pooling over time: the frame head in frame runs, else the
    clip heads applied to each frame."""
    h = model.features(x).mean(2)  # mean over frequency -> (B, 256, 31)
    e = model.dropout(h.max(2).values + h.mean(2))
    k, u = model.known_head(e), model.unknown_head(e)
    if FRAME:
        fs = frame_head(h)
    else:
        ht = h.transpose(1, 2)
        fs = torch.cat([model.known_head(ht), model.unknown_head(ht)], 2).transpose(1, 2)
    return k, u, fs
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs) if args.schedule == "cosine" else None
N_BATCHES = (len(data["train"][0]) + args.batch - 1) // args.batch
W_BATCHES = min(N_BATCHES, args.max_batches) if args.max_batches else N_BATCHES  # batches per epoch (warmup length)
T_BATCHES = args.epochs * W_BATCHES


def lr_at(t):
    """warmup_linear LR at global batch index t (0-based, counting skipped batches too)."""
    if T_BATCHES <= W_BATCHES:
        return args.lr * (t + 1) / W_BATCHES
    return args.lr * min((t + 1) / W_BATCHES, (T_BATCHES - t) / (T_BATCHES - W_BATCHES))
bce = nn.BCEWithLogitsLoss()
if args.weighted:  # pos_weight = negatives / positives per label on the training set
    _pos = data["train"][1].sum(0)
    pw = (len(data["train"][1]) - _pos) / _pos.clamp(min=1)
    crit_k = nn.BCEWithLogitsLoss(pos_weight=pw[:-1].to(dev))
    crit_u = nn.BCEWithLogitsLoss(pos_weight=pw[-1:].to(dev))
    log("pos_weight " + ", ".join(f"{k} {w:.1f}" for k, w in zip(known + ["unknown"], pw.tolist())))
else:
    crit_k = crit_u = bce
log(f"{type(model).__name__} {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params; "
    f"loss {'weighted' if args.weighted else 'unweighted'} BCE; {'all epochs' if args.full_epochs else 'early stopping'}")


def predict(split):
    """Returns probabilities, the training-objective loss without the frame loss (weighted if --weighted), the
    unweighted loss, and both Unknown scores (N, 2: clip head, max over the 31 frames; NaN for --model improved).
    The Unknown column of the probabilities is the frame score in frame runs, else the clip head."""
    X, Y, _ = data[split]
    model.eval()
    if FRAME:
        frame_head.eval()
    probs, loss, uloss, alt = [], 0.0, 0.0, []
    with torch.inference_mode():
        for i in range(0, len(X), 128):
            x = ((X[i:i + 128].to(dev).float() - mean) / std)[:, None]
            y = Y[i:i + 128].to(dev)
            if args.model == "slim":
                k, u, fs = slim_forward(x)
                puf = frames.frame_unknown(fs, len(known), 0).float().cpu()
            else:
                k, u = model(x)
                puf = torch.full((len(y),), float("nan"))
            loss += (crit_k(k, y[:, :-1]) + crit_u(u, y[:, -1:])).item() * len(y)
            uloss += (bce(k, y[:, :-1]) + bce(u, y[:, -1:])).item() * len(y)
            p = torch.sigmoid(torch.cat((k, u), 1)).float().cpu()
            alt.append(torch.stack([p[:, -1], puf], 1).numpy())
            if FRAME:
                p[:, -1] = puf
            probs.append(p.numpy())
    return np.concatenate(probs), loss / len(X), uloss / len(X), np.concatenate(alt)


g = torch.Generator().manual_seed(args.seed)
Ytr = data["train"][1]
Yd = data["dev"][1].numpy().astype(int)
history, best, bad, steps = [], float("inf"), 0, 0
start = 1
import glob, re
cks = sorted(glob.glob(os.path.join(args.out, "ckpt_ep*.pt"))) if args.resume else []
last = torch.load(cks[-1], map_location="cpu", weights_only=False) if cks else None
if args.resume and last is None:
    log("--resume: no checkpoint found, starting fresh")
if last is not None and "optimizer_state" in last:
    # exact resume: everything needed to continue as if never interrupted
    if last.get("schedule") != args.schedule or last.get("epochs") != args.epochs:
        raise SystemExit(f"refusing to resume {cks[-1]}: it was written with schedule {last.get('schedule')}, "
                         f"epochs {last.get('epochs')}; this run has schedule {args.schedule}, epochs {args.epochs}")
    changed = {k: (last[k], getattr(args, k)) for k in ("model", "train_set", "dataset", "clip_grad", "frame_w", "pretrained")
               if k in last and last[k] != getattr(args, k)}
    if changed:
        raise SystemExit(f"refusing to resume {cks[-1]}: settings differ (checkpoint, now): {changed}")
    model.load_state_dict(last["model_state"])
    if FRAME:
        frame_head.load_state_dict(last["frame_head_state"])
    opt.load_state_dict(last["optimizer_state"])
    if sched is not None:
        sched.load_state_dict(last["scheduler_state"])
    g.set_state(last["shuffle_generator_state"])
    torch.set_rng_state(last["torch_rng_state"])
    if dev.type == "xpu" and last.get("xpu_rng_state") is not None:
        torch.xpu.set_rng_state(last["xpu_rng_state"])
    if dev.type == "cuda" and last.get("cuda_rng_state") is not None:
        torch.cuda.set_rng_state(last["cuda_rng_state"])
    if dev.type == "mps" and last.get("mps_rng_state") is not None:
        torch.mps.set_rng_state(last["mps_rng_state"])
    if last.get("numpy_rng_state") is not None:
        np.random.set_state(last["numpy_rng_state"])
    history, best, bad, steps = last["history"], last["best"], last["bad"], last["steps"]
    start = last["epoch"] + 1
    log(f"resumed exactly from {os.path.basename(cks[-1])}: continuing at epoch {start} "
        f"(optimizer, scheduler, RNG and history restored)")
elif last is not None:
    log(f"{os.path.basename(cks[-1])} is an old weights-only checkpoint: falling back to approximate resume")
    model.load_state_dict(last["model_state"])
    start = last["epoch"] + 1
    # rebuild per-epoch history from the earlier log lines
    pat = re.compile(r"epoch\s+(\d+) train ([\d.]+) val ([\d.]+)(?: \(unweighted ([\d.]+)\))? val macro-AP ([\d.]+) "
                     r"val unk AP ([\d.]+) (\d+)s \((\d+) clips/s\)")
    seen = {}
    for line in open(os.path.join(args.out, "log.txt")):
        m = pat.search(line)
        if m and int(m.group(1)) < start:
            e = int(m.group(1))
            seen[e] = {"epoch": e, "train_loss": float(m.group(2)), "validation_loss": float(m.group(3)),
                       "validation_loss_unweighted": float(m.group(4) or m.group(3)),
                       "validation_known_macro_ap": float(m.group(5)), "validation_unknown_ap": float(m.group(6)),
                       "steps": e * ((len(Xtr) + args.batch - 1) // args.batch), "train_seconds": float("nan"),
                       "seconds": float(m.group(7)), "clips_per_s": float(m.group(8)),
                       "lr_start": float("nan"), "skipped_batches": float("nan")}
    history = [seen[e] for e in range(1, start)]
    steps = history[-1]["steps"]
    for h in history:
        if h["validation_loss"] < best:
            best, bad = h["validation_loss"], 0
        else:
            bad += 1
    for _ in range(1, start):  # put LR schedule and shuffle generator where they were
        if sched is not None:
            sched.step()
        torch.randperm(len(Xtr), generator=g)
    lr_note = f", lr {opt.param_groups[0]['lr']:.2e}" if sched is not None else ""
    log(f"resumed from {os.path.basename(cks[-1])}: continuing at epoch {start}{lr_note} (fresh Adam state)")


def save_atomic(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


for epoch in range(start, args.epochs + 1):
    t0 = time.time()
    model.train()
    if FRAME:
        frame_head.train()
    perm = torch.randperm(len(Xtr), generator=g)
    tl, n, skipped, fl_sum = 0.0, 0, 0, 0.0
    lr_start = lr_at((epoch - 1) * W_BATCHES) if sched is None else opt.param_groups[0]["lr"]
    for b, i in enumerate(range(0, len(perm), args.batch)):
        if args.max_batches and b >= args.max_batches:
            break
        if sched is None:  # warmup_linear: LR from the global batch index, so resume is exact
            for pg in opt.param_groups:
                pg["lr"] = lr_at((epoch - 1) * W_BATCHES + b)
        idx = perm[i:i + args.batch]
        if FRAME:
            xa, shift, tkeep = augment((Xtr[idx].to(dev).float() - mean) / std, info=True)
            x = xa[:, None]
        else:
            x = augment((Xtr[idx].to(dev).float() - mean) / std)[:, None]
        y = Ytr[idx].to(dev)
        if FRAME:
            k, u, fs = slim_forward(x)
            pr, ur = FT.raster(idx)
            tgt, val = FT.targets(pr.to(dev), ur.to(dev), shift, tkeep)
            fl = frames.frame_loss(fs, tgt, val, len(known))
            loss = crit_k(k, y[:, :-1]) + crit_u(u, y[:, -1:]) + args.frame_w * fl
        else:
            k, u = model(x)
            loss = crit_k(k, y[:, :-1]) + crit_u(u, y[:, -1:])
        if not torch.isfinite(loss):  # seen on the Arc GPU under memory pressure; weights are untouched
            skipped += 1
            log(f"  nonfinite loss at epoch {epoch} batch {b}: skipped ({skipped} this epoch)")
            if skipped > 20:
                raise RuntimeError("Nonfinite loss")
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.clip_grad:
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(frame_head.parameters()) if FRAME
                                           else model.parameters(), args.clip_grad)
        opt.step()
        steps += 1
        tl += loss.item() * len(idx)
        n += len(idx)
        if FRAME:
            fl_sum += fl.item() * len(idx)
    t_train = time.time() - t0
    if sched is not None:
        sched.step()
    if dev.type == "xpu":  # free cached GPU memory between training and validation (shared-RAM GPU)
        torch.xpu.synchronize()
        torch.xpu.empty_cache()
    dp, dloss, dloss_u, _ = predict("dev")
    if dev.type == "xpu":
        torch.xpu.empty_cache()
        mem = f" gpu mem {torch.xpu.max_memory_reserved() / 1e9:.1f}GB peak"
        torch.xpu.reset_peak_memory_stats()
    else:
        mem = ""
    sel = select_validation_thresholds(Yd, dp, known)
    vm = calculate_metrics(Yd, dp, sel["thresholds"], data["dev"][2], known)
    history.append({"epoch": epoch, "train_loss": tl / n, "validation_loss": dloss,
                    "validation_loss_unweighted": dloss_u,
                    "validation_known_macro_ap": vm["known_macro_average_precision"],
                    "validation_unknown_ap": vm["unknown_average_precision"], "steps": steps,
                    "train_seconds": t_train, "seconds": time.time() - t0, "clips_per_s": n / t_train,
                    "lr_start": lr_start, "skipped_batches": skipped,
                    **({"train_frame_loss": fl_sum / n} if FRAME else {})})
    improved = dloss < best
    if improved:
        best, bad = dloss, 0
    else:
        bad += 1
    ckpt = {"epoch": epoch, "model_state": model.state_dict(), "thresholds": sel["thresholds"],
            "threshold_selection": sel, "known_species": known,
            # exact-resume state
            "optimizer_state": opt.state_dict(), "scheduler_state": sched.state_dict() if sched is not None else None,
            "shuffle_generator_state": g.get_state(), "torch_rng_state": torch.get_rng_state(),
            "xpu_rng_state": torch.xpu.get_rng_state() if dev.type == "xpu" else None,
            "cuda_rng_state": torch.cuda.get_rng_state() if dev.type == "cuda" else None,
            "mps_rng_state": torch.mps.get_rng_state() if dev.type == "mps" else None,
            "numpy_rng_state": np.random.get_state(),
            "history": history, "best": best, "bad": bad, "steps": steps,
            "schedule": args.schedule, "epochs": args.epochs, "model": args.model, "train_set": args.train_set,
            "dataset": args.dataset, "clip_grad": args.clip_grad, "frame_w": args.frame_w, "pretrained": args.pretrained,
            "frame_head_state": frame_head.state_dict() if FRAME else None}
    if args.full_epochs:
        save_atomic(ckpt, os.path.join(args.out, f"ckpt_ep{epoch:02d}.pt"))
    elif improved:
        save_atomic(ckpt, os.path.join(args.out, "best.pt"))
    log(f"epoch {epoch:2d} train {tl / n:.4f} val {dloss:.4f}"
        f"{f' (unweighted {dloss_u:.4f})' if args.weighted else ''} val macro-AP {vm['known_macro_average_precision']:.3f} "
        f"val unk AP {vm['unknown_average_precision']:.3f} {time.time() - t0:.0f}s ({n / t_train:.0f} clips/s){mem}"
        f"{'  *best' if improved else ''} lr {lr_start:.2e}{f' frame loss {fl_sum / n:.4f}' if FRAME else ''}"
        f"{f' skipped {skipped}' if skipped else ''}")
    if args.stop_after_epoch is not None and epoch >= args.stop_after_epoch:
        log(f"stopping after epoch {epoch} (--stop_after_epoch)")
        logf.close()
        sys.exit(0)
    if bad >= args.patience and not args.full_epochs:
        log(f"early stop after {epoch} epochs")
        break

with open(os.path.join(args.out, "history.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for h in history for k in h)))
    w.writeheader()
    w.writerows(history)

Yt = data["test"][1].numpy().astype(int)


def test_checkpoint(path, suffix, rule):
    """Load a saved epoch, score it on test with Jing's and our metrics, write files with `suffix`."""
    ck = torch.load(path, map_location=dev, weights_only=False)
    model.load_state_dict(ck["model_state"])
    if FRAME:
        frame_head.load_state_dict(ck["frame_head_state"])
    dp, _, _, da = predict("dev")
    tp, tloss, tloss_u, ta = predict("test")
    # 1) Jing's test metrics, thresholds frozen from validation
    jm = evaluate_predictions(Yt, tp, ck["thresholds"], data["test"][2], known)
    jm.update(best_epoch=ck["epoch"], selection_rule=rule, epochs_run=len(history), device=str(dev),
              n_train=len(Xtr), args=vars(args))
    json.dump(jm, open(os.path.join(args.out, f"test_metrics_jing{suffix}.json"), "w"), indent=2)
    # 2) our shared evaluation (models/evaluate.py), same as our M1 results
    om = our_evaluate.evaluate(rows["dev"], dp[:, :-1], dp[:, -1:], rows["test"], tp[:, :-1], tp[:, -1:], known,
                              "recording" if args.dataset == "acad" else "session")  # bootstrap unit, as in models/common.py
    om.update(best_epoch=ck["epoch"], selection_rule=rule, test_loss=tloss, test_loss_unweighted=tloss_u)
    json.dump(om, open(os.path.join(args.out, f"test_metrics_ours{suffix}.json"), "w"), indent=2)
    with open(os.path.join(args.out, f"test_predictions{suffix}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "eval_type"] + [f"p_{k}" for k in known] + ["p_unknown", "p_unknown_clip",
                                                                           "p_unknown_frame"])
        for r, p, a2 in zip(rows["test"], tp, ta):
            w.writerow([r["clip_id"], r["eval_type"]] + [f"{v:.6g}" for v in p] + [f"{v:.6g}" for v in a2])
    if args.model == "slim":  # both Unknown scores of this model on test
        us = {"unknown_score_main": "frame (max over the 31 frames)" if FRAME else "clip"}
        for j, name in enumerate(("clip", "frame")):
            us[f"unknown_score_{name}"] = frames.unknown_summary(data["test"][2], Yt[:, -1], ta[:, j],
                                                                 our_evaluate.average_precision)
        json.dump(us, open(os.path.join(args.out, f"test_unknown_scores{suffix}.json"), "w"), indent=2)
        log("[Unknown scores] main " + us["unknown_score_main"] + "; " + "; ".join(
            f"{n}: " + ", ".join(f"{k} {v:.3f}" if v is not None else f"{k} na" for k, v in us[f"unknown_score_{n}"].items())
            for n in ("clip", "frame")))
    log(f"=== {rule}: epoch {ck['epoch']} ===")
    log(f"[Jing metrics] known macro-AP {jm['known_macro_average_precision']:.3f}, unknown AP "
        f"{jm['unknown_average_precision']:.3f}, unknown P {jm['unknown_precision']}, R {jm['unknown_recall']}")
    for e, gr in jm["groups"].items():
        log(f"  {e:5s} n={gr['num_samples']:4d} known exact {gr['known_exact_match_rate']}, joint exact "
            f"{gr['joint_exact_match_rate']}, unk recall {gr['unknown_recall']}, unk FA {gr['unknown_false_alarm_rate']}")
    log(f"[Our metrics] known macro-AP {om['known_macro_ap']:.3f} (CI {om['known_macro_ap_ci95'][0]:.3f}-"
        f"{om['known_macro_ap_ci95'][1]:.3f}); unknown AP head {om['unknown_ap_head']:.3f}, 1-max p {om['unknown_ap_1_minus_maxp']:.3f}")
    for e, c in om["test_cases"].items():
        log(f"  {e:5s} pass {c['pass']:.3f}")


if args.full_epochs:
    # what the usual rule (lowest val loss, stop after `patience` epochs without improvement) would have picked
    b, bad, ep_rule = float("inf"), 0, 1
    for h in history:
        if h["validation_loss"] < b:
            b, bad, ep_rule = h["validation_loss"], 0, h["epoch"]
        else:
            bad += 1
        if bad >= args.patience:
            break
    ep_ap = max(history, key=lambda h: h["validation_known_macro_ap"])["epoch"]
    log(f"val-loss rule (patience {args.patience}) picks epoch {ep_rule}; best val macro-AP is epoch {ep_ap}")
    test_checkpoint(os.path.join(args.out, f"ckpt_ep{ep_rule:02d}.pt"), "_valloss", "val loss, patience rule")
    test_checkpoint(os.path.join(args.out, f"ckpt_ep{ep_ap:02d}.pt"), "_valap", "best val macro-AP")
else:
    test_checkpoint(os.path.join(args.out, "best.pt"), "", "val loss, patience rule")
log("done")
