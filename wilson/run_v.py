"""Wilson's runs on the team's ImprovedBirdCNN (40 epochs, warmup + linear decay): M2, M3, M3', M5 and the
count-head variants V1-V3. See README.md for the experiment list.

--variant
  m2  ImprovedBirdCNN on all train clips; BCE on the known outputs + BCE on the Unknown output (team M2). No mixing.
  m3  m2 + the team's matched-pair rank loss on the Unknown logit (team_code_e3d1e96/m3_ranking.py, unchanged):
      rank_weight * f(rank_margin + s_neg - s_pos), f = relu (--rank_fn relu, team M3) or tanh (--rank_fn tanh,
      M3'); pair blocks co-batched by PairBatchSampler; pairs within a site (UHH) or session (HSN), as in the
      team's train.py. Targeted mixing (below) on by default.
  m5  the team's GatedContextCNN (team_code_e3d1e96/m4_model.py, unchanged) on [t-3, t-2, t-1, t] of one recording;
      context clips come from the same split, missing ones are masked (as in m4_dataset.py); one augmentation draw
      per sequence, applied to every clip of it.
  v1, v2, v3  ImprovedBirdCNN with the known outputs + K cumulative count outputs P(>=1 species) ... P(>=K)
      (K = 1, 2, 3; species = distinct species in the clip, known or not). No Unknown output; Unknown is computed:
          p_unknown = max_k  P'(>=k) * (1 - k-th highest known probability),   P' = running minimum over k
      Loss = BCE(known, mean) + BCE(count levels, mean). Targeted mixing (below) on by default.
Mixing (training only; in the power domain, partner gain U(-mix_gain, mix_gain) in natural-log power; labels =
union, count = number of distinct species in the union):
  targeted (--tmix_p, default 0.25 for m3 and v1-v3, else 0): an empty or E1 train clip gets a random E3 train clip
      (unknown species only) mixed in with probability tmix_p -> a new E3 (empty + E3) or E4 (E1 + E3) clip.
  random (--mix_p, default 0): any train clip with a random train clip. The 2026-12-03 V1/V2 runs in
      reference_results/ used --mix_p 0.5 --tmix_p 0; their M3 used no mixing.
Frame runs (--frame_w 1; any variant but m5): the same run plus a frame-level loss on the model's 31 frame scores
  (ImprovedBirdCNN's frame_scores before its attention pooling over time; 160 ms per frame) against the call boxes
  of <dataset>_calls.csv, and Unknown scored per frame (max over frames). Details in frames.py. The clip outputs and
  clip loss are unchanged. Every run, frame or not, also reports the other Unknown score (p_unknown_clip,
  p_unknown_frame); the main one (p_unknown, used for thresholds and metrics) is the frame score in frame runs.
Shared: all train clips; per-band normalisation from the 0-1-species train clips (team protocol); Adam 1e-3, batch 16,
the team's augmentation, LR warmup over epoch 1 then linear decay to 0 (per batch), gradient clipping at 5; every
epoch saved (ckpt_epXX.pt) with exact resume; thresholds (known and Unknown) chosen on dev every epoch.
Scoring: Jing's metrics.py / evaluate.py (d3bbcba) and our models/evaluate.py, plus test_extras*.json: Unknown AUROC
by clip type and site, session-bootstrap 95% CIs, count-head diagnostics (incl. the P(>=2) shortcut check).

Paths: code from jing_code/, team_code_e3d1e96/ and birdset/models/ next to this file (or ../Birdset/models);
data from $BIRDSET_DATA/<DATASET>/ (default birdset/ next to this file, or ../Birdset): <dataset>_labels.csv,
<dataset>_index.csv, species_split.json and data/mels/<clip_id>.npy. $TORCH_THREADS sets CPU threads (default 2).

Usage: python run_v.py --dataset uhh --variant v1 --out results_uhh_v1_tmix_lin40
       python run_v.py --dataset uhh --variant m3 --rank_fn tanh --out results_uhh_m3tanh_tmix_lin40
       python run_v.py --dataset uhh --variant v1 --out results_uhh_v1_tmix_lin40 --eval_epoch 23   # score one epoch
"""
import argparse, csv, glob, importlib.util, json, os, pathlib, sys, time

import numpy as np
import torch
from torch import nn

HERE = os.environ.get("REPLICA_HOME") or os.path.dirname(os.path.abspath(__file__))
TEAM = os.path.join(HERE, "team_code_e3d1e96")  # frozen copy of the team's model.py, m4_model.py, m3_ranking.py
sys.path.insert(0, os.path.join(HERE, "jing_code"))
from metrics import select_validation_thresholds, calculate_metrics  # noqa: E402  (Jing, d3bbcba)
from evaluate import evaluate_predictions  # noqa: E402  (Jing, d3bbcba)
BIRDSET = next(p for p in (os.path.join(HERE, "birdset"), os.path.join(HERE, "..", "Birdset")) if os.path.isdir(p))
DATA_ROOT = os.environ.get("BIRDSET_DATA") or BIRDSET
sys.path.append(os.path.join(BIRDSET, "models"))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


team_model = load_module("model", os.path.join(TEAM, "model.py"))  # m4_model.py does `from model import ...`
m4_model = load_module("m4_model", os.path.join(TEAM, "m4_model.py"))
m3_ranking = load_module("m3_ranking", os.path.join(TEAM, "m3_ranking.py"))
our_evaluate = load_module("our_evaluate", os.path.join(BIRDSET, "models", "evaluate.py"))
frames = load_module("frames", os.path.join(os.path.dirname(os.path.abspath(__file__)), "frames.py"))

ap = argparse.ArgumentParser()
ap.add_argument("--variant", choices=["m2", "m3", "m5", "v1", "v2", "v3"], required=True)
ap.add_argument("--dataset", choices=["uhh", "hsn"], required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--device", default="auto")
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--patience", type=int, default=4, help="only for the val-loss rule reported at the end; no early stop")
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--clip_grad", type=float, default=5.0)
ap.add_argument("--std_floor", type=float, default=0.45)
ap.add_argument("--mix_p", type=float, default=0.0,
                help="random mixing: probability that a train clip is mixed with a random train clip (V1/V2 of "
                     "2026-12-03 used 0.5)")
ap.add_argument("--tmix_p", type=float, default=None,
                help="targeted mixing: probability that an empty or E1 train clip gets a random E3 train clip mixed "
                     "in (-> new E3 / E4); default 0.25 for m3, v1-v3, else 0")
ap.add_argument("--mix_gain", type=float, default=1.0, help="mixing: partner gain U(-g, g) in natural-log power")
ap.add_argument("--rank_fn", choices=["relu", "tanh"], default="relu",
                help="m3 rank loss rank_weight * f(rank_margin + s_neg - s_pos): relu = team M3, tanh = M3'")
ap.add_argument("--rank_weight", type=float, default=0.25, help="m3 (team default)")
ap.add_argument("--rank_margin", type=float, default=1.0, help="m3 (team default)")
ap.add_argument("--frame_w", type=float, default=0.0,
                help="frame runs: weight of the frame-level loss (1 in jobs.txt); 0 = no frame loss (see frames.py)")
ap.add_argument("--hidden", type=int, default=256, help="m5 LSTM size (team default)")
ap.add_argument("--micro", type=int, default=1,
                help="split each batch into this many micro-batches and accumulate gradients (GPU memory; m5 on UHH). "
                     "Same update as one batch except that BatchNorm sees each micro-batch separately")
ap.add_argument("--limit", type=int, default=None, help="smoke tests: random subset of each split")
ap.add_argument("--max_batches", type=int, default=None, help="smoke tests: batches per epoch")
ap.add_argument("--resume", action="store_true")
ap.add_argument("--stop_after_epoch", type=int, default=None)
ap.add_argument("--eval_epoch", type=int, default=None, help="score ckpt_epXX.pt of --out on test and exit")
args = ap.parse_args()
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))  # 2 = leave the CPU to other work
VARIANT = args.variant
K = {"v1": 1, "v2": 2, "v3": 3}.get(VARIANT, 0)  # count levels; 0 = Unknown output (m2, m3, m5)
if args.tmix_p is None:
    args.tmix_p = 0.25 if VARIANT in ("m3", "v1", "v2", "v3") else 0.0
TMIX_P = args.tmix_p
MIXING = args.mix_p > 0 or TMIX_P > 0
if args.micro > 1 and VARIANT == "m3":
    raise SystemExit("--micro would split M3's pair blocks across micro-batches")
if MIXING and VARIANT == "m5":
    raise SystemExit("mixing is not implemented for m5 (context sequences)")
if args.mix_p > 0 and VARIANT == "m3":
    raise SystemExit("random mixing would alter M3's matched E2/E4 pairs; use --tmix_p (it only mixes into empty/E1)")
if args.rank_fn != "relu" and VARIANT != "m3":
    raise SystemExit("--rank_fn only applies to m3")
FRAME = args.frame_w > 0
if FRAME and VARIANT == "m5":
    raise SystemExit("--frame_w is not implemented for m5 (context sequences)")
if args.device == "auto":
    dev = torch.device("cuda" if torch.cuda.is_available() else
                       "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu")
else:
    dev = torch.device(args.device)
torch.manual_seed(args.seed)
np.random.seed(args.seed)
os.makedirs(args.out, exist_ok=True)
logf = open(os.path.join(args.out, "log.txt"), "a" if (args.resume or args.eval_epoch is not None) else "w")


def log(msg):
    print(msg, flush=True)
    logf.write(msg + "\n")
    logf.flush()


log(f"run_v.py {' '.join(sys.argv[1:])}")
DATA = os.path.join(DATA_ROOT, args.dataset.upper())
sp = json.load(open(os.path.join(DATA, "species_split.json")))
known = sp["known"]
NK = len(known)
all_species = known + sp["train_unknown"] + sp["dev_unknown"] + sp["test_unknown"]
TYPES = ("empty", "E1", "E2", "E3", "E4")
index = {r["clip_id"]: r for r in csv.DictReader(open(os.path.join(DATA, f"{args.dataset}_index.csv")))}
all_rows = list(csv.DictReader(open(os.path.join(DATA, f"{args.dataset}_labels.csv"))))
for r in all_rows:
    ix = index[r["clip_id"]]
    r["file"], r["site"], r["clip_idx"] = ix["file"], ix["site"], int(ix["clip_idx"])
    r["species_codes"] = [s for s in all_species if ix[s] == "1"]
    if len(r["species_codes"]) != int(r["n_species"]):
        raise SystemExit(f"species count mismatch in {r['clip_id']}")
del index
rows = {s: [r for r in all_rows if r["split"] == s] for s in ("train", "dev", "test")}
if args.limit:
    rng = np.random.default_rng(0)
    rows = {s: [rs[i] for i in sorted(rng.choice(len(rs), min(args.limit, len(rs)), replace=False))]
            for s, rs in rows.items()}
mel_dir = os.path.join(DATA, "data", "mels")


def targets(rs):
    """Training targets: known species + (Unknown) or + (n_species >= 1, ..., n_species >= K)."""
    aux = ([[float(int(r["n_species"]) >= j) for j in range(1, K + 1)] for r in rs] if K
           else [[float(r["unknown"])] for r in rs])
    return torch.tensor([[float(r[k]) for k in known] + a for r, a in zip(rs, aux)])


data = {}
for s, rs in rows.items():
    t0 = time.time()
    X = torch.from_numpy(np.stack([np.load(os.path.join(mel_dir, r["clip_id"] + ".npy")) for r in rs])
                         .astype(np.float16, copy=False))
    data[s] = {"X": X, "Y": targets(rs), "types": [r["eval_type"] for r in rs], "rows": rs,
               "Ym": np.array([[int(r[k]) for k in known] + [int(r["unknown"])] for r in rs])}  # metric truth
    log(f"loaded {s}: {len(rs)} clips in {time.time() - t0:.0f}s")
Xtr, Ytr = data["train"]["X"], data["train"]["Y"]

# Per-band normalisation from the 0-1-species train clips only (all frames), as in the team's protocol
m1_idx = torch.tensor([i for i, r in enumerate(rows["train"]) if r["n_species"] in ("0", "1")])
s1 = torch.zeros(128, dtype=torch.float64)
s2 = torch.zeros(128, dtype=torch.float64)
for i in range(0, len(m1_idx), 1024):
    b = Xtr[m1_idx[i:i + 1024]].double()
    s1 += b.sum((0, 2))
    s2 += (b ** 2).sum((0, 2))
nf = len(m1_idx) * Xtr.shape[2]
mean_np = (s1 / nf).float()
std_raw = ((s2 / nf - (s1 / nf) ** 2).clamp(min=1e-12).sqrt()).float()
std_np = std_raw.clamp(min=args.std_floor)
json.dump({"source_split": "train (0 or 1 species)", "n_clips": len(m1_idx), "band_mean": mean_np.tolist(),
           "band_std": std_np.tolist(), "std_floor": args.std_floor, "band_std_raw": std_raw.tolist()},
          open(os.path.join(args.out, "train_norm_m1.json"), "w"))
mean, std = mean_np.to(dev)[:, None], std_np.to(dev)[:, None]
log(f"device {dev}; variant {VARIANT}; train {len(Xtr)} clips ({len(m1_idx)} with 0-1 species for the norm), "
    f"dev {len(rows['dev'])}, test {len(rows['test'])}; {int((std_raw < args.std_floor).sum())} band(s) std-floored")

# ---- model
if VARIANT == "m5":
    model = m4_model.GatedContextCNN(NK, hidden=args.hidden).to(dev)
else:  # ImprovedBirdCNN(n) has n + 1 outputs: NK known + 1 Unknown (m2, m3) or NK known + K count levels (v*)
    model = team_model.ImprovedBirdCNN(NK + max(K, 1) - 1).to(dev)


def forward(x):
    """Single-clip models -> (known logits, Unknown logit or K count logits)."""
    out = torch.cat(model(x), 1)
    return out[:, :NK], out[:, NK:]


def forward_frames(x):
    """ImprovedBirdCNN.forward written out (same operations, same clip outputs as forward()), also returning the
    frame scores before the attention pooling: (known logits, aux logits, frame logits (B, NK + A, 31))."""
    h = model.frames(x)
    scores = model.frame_scores(h)
    out = (scores * torch.softmax(model.attention(h), dim=-1)).sum(dim=-1)
    return out[:, :NK], out[:, NK:], scores


FT = None
if FRAME:
    FT = frames.FrameTargets([r["clip_id"] for r in rows["train"]],
                             frames.calls_path(DATA, BIRDSET, args.dataset), known, sp["train_unknown"], K)
    log(f"frame loss (weight {args.frame_w}): {FT.n_calls} calls in the train clips, {FT.n_counted} behind the "
        f"labels; targets per 160 ms frame for {NK} known species + {'Unknown' if not K else f'{K} count levels'}")


opt = torch.optim.Adam(model.parameters(), lr=args.lr)
bce = nn.BCEWithLogitsLoss()
N_BATCHES = (len(Xtr) + args.batch - 1) // args.batch
W_BATCHES = min(N_BATCHES, args.max_batches) if args.max_batches else N_BATCHES  # batches per epoch = warmup length
T_BATCHES = args.epochs * W_BATCHES


def lr_at(t):
    """Warmup over the first epoch, then linear decay to 0, at global batch index t."""
    if T_BATCHES <= W_BATCHES:
        return args.lr * (t + 1) / W_BATCHES
    return args.lr * min((t + 1) / W_BATCHES, (T_BATCHES - t) / (T_BATCHES - W_BATCHES))


log(f"{type(model).__name__} {sum(p.numel() for p in model.parameters()) / 1e6:.3f}M params; "
    f"{'count levels ' + str(K) if K else 'Unknown output'}; "
    f"{f'mixing: random p={args.mix_p}, targeted E3 p={TMIX_P}, gain +-{args.mix_gain}' if MIXING else 'no mixing'}; "
    f"{args.epochs} epochs warmup+linear, clip_grad {args.clip_grad}")

# ---- M3: matched pairs (team code)
sampler, partners, pair_audit, TR_IDS = None, {}, None, [r["clip_id"] for r in rows["train"]]
if VARIANT == "m3":
    group_field = "session_id" if args.dataset == "hsn" else "site_id"
    team_rows = [{"clip_id": r["clip_id"], "split": r["split"], "species_codes": r["species_codes"],
                  "labels": [int(r[k]) for k in known] + [int(r["unknown"])], "case": r["eval_type"],
                  "recording_id": r["file"], "site_id": r["site"], "session_id": str(r["session"])}
                 for r in rows["train"]]
    split_for_pairs = {k: sp[k] for k in ("known", "train_unknown", "dev_unknown", "test_unknown")}
    blocks, pair_audit = m3_ranking.make_pair_blocks(team_rows, split_for_pairs, args.seed, group_field)
    sampler = m3_ranking.PairBatchSampler(len(team_rows), args.batch, blocks, args.seed,
                                          prioritize_pairs=bool(args.max_batches))
    partners = m3_ranking.partner_ids(blocks, team_rows, "matched")
    manifest = pathlib.Path(args.out) / "pairs.jsonl"
    if not manifest.exists():
        m3_ranking.write_pair_manifest(manifest, blocks, team_rows, group_field)
    json.dump({"group_field": group_field, **pair_audit}, open(os.path.join(args.out, "pairs_audit.json"), "w"),
              indent=2, default=str)
    log(f"M3 pairs: {pair_audit['controlled_pairs']} matched pairs in {len(blocks)} blocks, within {group_field}; "
        f"rank loss {args.rank_weight} * {args.rank_fn}({args.rank_margin} + s_neg - s_pos)")

# ---- M5: context clips [t-3, t-2, t-1] of the same recording, within the same split (-1 = missing)
CTX = {}
if VARIANT == "m5":
    for s, rs in rows.items():
        pos = {}
        for i, r in enumerate(rs):
            key = (r["file"], r["clip_idx"])
            if key in pos:
                raise SystemExit(f"two clips share recording/index {key}")
            pos[key] = i
        CTX[s] = torch.tensor([[pos.get((r["file"], r["clip_idx"] - b), -1) for b in (3, 2, 1)] for r in rs],
                              dtype=torch.long)
    log("M5 context: share of sequences with all 3 earlier clips " +
        ", ".join(f"{s} {(c >= 0).all(1).float().mean():.1%}" for s, c in CTX.items()))

# ---- mixing within the train set: random (--mix_p) and targeted E3 (--tmix_p)
Str = torch.tensor([[s in set(r["species_codes"]) for s in all_species] for r in rows["train"]], dtype=torch.bool)
TR_TYPES = np.array(data["train"]["types"])
E3_POOL = torch.from_numpy(np.flatnonzero(TR_TYPES == "E3"))
TMIX_BASE = torch.from_numpy(np.isin(TR_TYPES, ["empty", "E1"]))
if TMIX_P > 0:
    if len(E3_POOL) == 0:
        log("targeted mixing: no E3 clip in the train set, so it is off")
        TMIX_P = 0.0
        MIXING = args.mix_p > 0
    else:
        log(f"targeted mixing p={TMIX_P}: {int(TMIX_BASE.sum())} empty/E1 train clips can receive one of "
            f"{len(E3_POOL)} E3 train clips")
gmix = torch.Generator().manual_seed(args.seed + 1)


def mix_batch(idx):
    """Raw log-power batch (B, F, T) on dev, targets (B, NK + 1: known + Unknown) for m* or (B, NK + K: known +
    count levels) for v*, number of mixed clips, frame-run call rasters (or None). A mixed clip adds the partner's power (mels are ln(power + 1e-6));
    labels = union, count = distinct species in the union.
      random (--mix_p): any train clip with a random train clip;
      targeted (--tmix_p): an empty or E1 clip not already mixed, with a random E3 clip -> a new E3 or E4 clip."""
    x = Xtr[idx].to(dev).float()
    yk = Ytr[idx, :NK].clone()
    S = Str[idx].clone()
    B = len(idx)
    m = torch.rand(B, generator=gmix) < args.mix_p
    partner = torch.randint(0, len(Xtr), (B,), generator=gmix)
    gain = (torch.rand(B, generator=gmix) * 2 - 1) * args.mix_gain
    if TMIX_P > 0:  # drawn after the random-mixing draws: with --tmix_p 0 the stream is that of the earlier V runs
        t = (torch.rand(B, generator=gmix) < TMIX_P) & TMIX_BASE[idx] & ~m
        e3 = E3_POOL[torch.randint(0, len(E3_POOL), (B,), generator=gmix)]
        partner = torch.where(t, e3, partner)
        m = m | t
    mi = m.nonzero().squeeze(1)
    ya = None if K else Ytr[idx, NK:].clone()  # m*: the Unknown target
    fr = FT.raster(idx) if FRAME else None  # frame runs: call rasters (pos, unc), mixed as the union below
    if len(mi):
        p = partner[mi]
        x2 = Xtr[p].to(dev).float()
        pw = ((x[mi].exp() - 1e-6).clamp(min=0) +
              gain[mi].to(dev)[:, None, None].exp() * (x2.exp() - 1e-6).clamp(min=0))
        x[mi] = torch.log(pw + 1e-6)
        yk[mi] = torch.maximum(yk[mi], Ytr[p, :NK])
        S[mi] = S[mi] | Str[p]
        if not K:
            ya[mi] = torch.maximum(ya[mi], Ytr[p, NK:])
        if FRAME:
            pp, up = FT.raster(p)
            fr[0][mi] |= pp
            fr[1][mi] |= up
    if K:
        n = S.sum(1)
        ya = torch.stack([(n >= j).float() for j in range(1, K + 1)], 1)
    return x, torch.cat([yk, ya], 1).to(dev), len(mi), fr


def augment(x, info=False):
    """The team's augment_batch, batched: gain U(-1,1) in log power (= +gain/std after normalising),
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


def augment_seq(x, msk):
    """augment() with one draw per sequence applied to every clip of it (as m4_dataset.py); x (B, L, F, T)."""
    B, L, F, T = x.shape
    x = x + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) / std
    shift = torch.randint(0, T, (B, 1), device=dev)
    ti = (torch.arange(T, device=dev)[None, :] - shift) % T
    x = x.gather(3, ti[:, None, None, :].expand(B, L, F, T))
    keep = torch.ones(B, 1, F, T, dtype=torch.bool, device=dev)
    for size, n, axis in ((40, T, 3), (12, F, 2)):
        for _ in range(2):
            w = torch.randint(0, size + 1, (B, 1), device=dev)
            start = (torch.rand(B, 1, device=dev) * (n - w + 1)).floor().long()
            pos = torch.arange(n, device=dev)[None, :]
            m = (pos >= start) & (pos < start + w)
            keep &= ~(m[:, None, None, :] if axis == 3 else m[:, None, :, None])
    return x * keep * msk[:, :, None, None]


def computed_unknown(pk, pc):
    """max_k P'(>=k) * (1 - k-th highest known probability); P' = running minimum (monotone in k)."""
    pc = torch.cummin(pc, dim=1).values
    kth = pk.topk(pc.shape[1], dim=1).values
    return (pc * (1 - kth)).max(dim=1).values


FL_LAST = [None]  # frame runs: frame loss of the last batch (for the log)


def train_batch(idx):
    """-> loss, number of mixed clips, (rank loss, pairs) or None."""
    if VARIANT == "m5":
        seq = torch.cat([CTX["train"][idx], idx[:, None]], 1)
        msk = (seq >= 0).to(dev)
        x = augment_seq((Xtr[seq.clamp(min=0)].to(dev).float() - mean) / std, msk)
        k, a = model(x, msk)
        y = Ytr[idx].to(dev)
        return bce(k, y[:, :NK]) + bce(a, y[:, NK:]), 0, None
    if MIXING:
        xr, y, nmix, fr = mix_batch(idx)
        if FRAME:
            xa, shift, tkeep = augment((xr - mean) / std, info=True)
            k, a, fs = forward_frames(xa[:, None])
        else:
            k, a = forward(augment((xr - mean) / std)[:, None])
    else:
        if FRAME:
            xa, shift, tkeep = augment((Xtr[idx].to(dev).float() - mean) / std, info=True)
            k, a, fs = forward_frames(xa[:, None])
            fr = FT.raster(idx)
        else:
            k, a = forward(augment((Xtr[idx].to(dev).float() - mean) / std)[:, None])
        y, nmix = Ytr[idx].to(dev), 0
    loss = bce(k, y[:, :NK]) + bce(a, y[:, NK:])
    if FRAME:
        tgt, val = FT.targets(fr[0].to(dev), fr[1].to(dev), shift, tkeep)
        fl = frames.frame_loss(fs, tgt, val, NK)
        FL_LAST[0] = fl.detach()
        loss = loss + args.frame_w * fl
    if VARIANT == "m3":  # pair clips are E2/E4, never mixed (targeted mixing only touches empty/E1 clips)
        neg, pos = m3_ranking.batch_pair_indices([TR_IDS[i] for i in idx.tolist()], partners)
        if neg:
            d = args.rank_margin + a[neg, 0] - a[pos, 0]
            rank = (d.tanh() if args.rank_fn == "tanh" else d.relu()).mean()
            return loss + args.rank_weight * rank, nmix, (rank.detach(), len(neg))
    return loss, nmix, None


def predict(split):
    """-> metric probabilities (N, NK + 1: known + Unknown, computed for v*), count probabilities (N, K) or None,
    clip loss (training objective without the frame loss), known-only BCE, both Unknown scores (N, 2: clip score,
    frame score = max over the 31 frames; NaN for m5). The Unknown column of the first is the frame score in frame
    runs, else the clip score."""
    X, Y = data[split]["X"], data[split]["Y"]
    model.eval()
    probs, counts, loss, lk, alt = [], [], 0.0, 0.0, []
    bs = 32 if VARIANT == "m5" else 128
    with torch.inference_mode():
        for i in range(0, len(X), bs):
            y = Y[i:i + bs].to(dev)
            if VARIANT == "m5":
                ids = torch.arange(i, min(i + bs, len(X)))
                seq = torch.cat([CTX[split][ids], ids[:, None]], 1)
                msk = (seq >= 0).to(dev)
                x = ((X[seq.clamp(min=0)].to(dev).float() - mean) / std) * msk[:, :, None, None]
                k, a = model(x, msk)
                puf = torch.full((len(y),), float("nan"))
            else:
                k, a, fs = forward_frames(((X[i:i + bs].to(dev).float() - mean) / std)[:, None])
                puf = frames.frame_unknown(fs, NK, K).float().cpu()
            l_k, l_a = bce(k, y[:, :NK]).item(), bce(a, y[:, NK:]).item()
            loss += (l_k + l_a) * len(y)
            lk += l_k * len(y)
            pk, pa = torch.sigmoid(k).float().cpu(), torch.sigmoid(a).float().cpu()
            if K:
                pu = computed_unknown(pk, pa)
                counts.append(pa.numpy())
            else:
                pu = pa[:, 0]
            alt.append(torch.stack([pu, puf], 1).numpy())
            if FRAME:
                pu = puf
            probs.append(torch.cat([pk, pu[:, None]], 1).numpy())
    return (np.concatenate(probs), (np.concatenate(counts) if K else None), loss / len(X), lk / len(X),
            np.concatenate(alt))


# ---- extra diagnostics (numpy; no sklearn in this venv)
def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return None
    s = np.concatenate([pos, neg])
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]  # average ranks (ties)
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def ap_score(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    return float(our_evaluate.average_precision(y, s)) if y.sum() > 0 else None


def boot(fn, groups, n=1000, seed=0):
    """95% interval over bootstrap resamples of sessions."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    members = [np.flatnonzero(groups == gg) for gg in ug]
    vals = []
    for _ in range(n):
        v = fn(np.concatenate([members[j] for j in rng.integers(0, len(ug), len(ug))]))
        if v is not None:
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None


def dev_diag(P, C, A):
    types, u, pu = np.array(data["dev"]["types"]), data["dev"]["Ym"][:, -1], P[:, -1]
    d = {"dev_unknown_auroc": auroc(pu[u == 1], pu[u == 0]),
         "dev_unknown_auroc_E4_vs_E2": auroc(pu[types == "E4"], pu[types == "E2"])}
    if VARIANT != "m5":
        for j, name in enumerate(("clip", "frame")):
            s = A[:, j]
            d[f"dev_unknown_auroc_{name}_score"] = auroc(s[u == 1], s[u == 0])
            d[f"dev_unknown_auroc_E4_vs_E2_{name}_score"] = auroc(s[types == "E4"], s[types == "E2"])
    if C is not None:
        Cm = np.minimum.accumulate(C, axis=1)
        for j in range(K):
            for t in TYPES:
                d[f"dev_p_ge{j + 1}_{t}"] = float(Cm[types == t, j].mean()) if (types == t).any() else None
    return d


def score_summary(split, s):
    types, u = np.array(data[split]["types"]), data[split]["Ym"][:, -1]
    return {"ap": ap_score(u, s), "auroc": auroc(s[u == 1], s[u == 0]),
            "auroc_E4_vs_E2": auroc(s[types == "E4"], s[types == "E2"]),
            "auroc_E3_vs_E1": auroc(s[types == "E3"], s[types == "E1"]),
            "auroc_E3_vs_empty": auroc(s[types == "E3"], s[types == "empty"])}


def extras(split, P, C, A):
    rs = data[split]["rows"]
    types, u, pu = np.array(data[split]["types"]), data[split]["Ym"][:, -1], P[:, -1]
    groups, sites = np.array([r["session"] for r in rs]), np.array([r["site"] for r in rs])
    neg = u == 0
    e = {"n": len(rs), "n_unknown": int(u.sum()), "unknown_ap": ap_score(u, pu),
         "unknown_ap_ci95": boot(lambda ii: ap_score(u[ii], pu[ii]), groups),
         "unknown_auroc": auroc(pu[u == 1], pu[neg]),
         "unknown_auroc_ci95": boot(lambda ii: auroc(pu[ii][u[ii] == 1], pu[ii][u[ii] == 0]), groups),
         "unknown_auroc_positives_vs": {t: auroc(pu[u == 1], pu[types == t]) for t in ("empty", "E1", "E2")},
         "unknown_auroc_vs_negatives": {t: auroc(pu[types == t], pu[neg]) for t in ("E3", "E4")},
         "unknown_auroc_E4_vs_E2": auroc(pu[types == "E4"], pu[types == "E2"]),
         "unknown_auroc_E4_vs_E2_ci95": boot(lambda ii: auroc(pu[ii][types[ii] == "E4"], pu[ii][types[ii] == "E2"]),
                                             groups),
         "unknown_auroc_E3_vs_E1": auroc(pu[types == "E3"], pu[types == "E1"]),
         "unknown_mean_p_by_type": {t: float(pu[types == t].mean()) for t in TYPES if (types == t).any()},
         "bootstrap": "1000 resamples of sessions",
         "unknown_score_main": "frame (max over the 31 frames)" if FRAME else "clip"}
    if VARIANT != "m5":  # both Unknown scores of this model; one of them is the main score above
        e["unknown_score_clip"] = score_summary(split, A[:, 0])
        e["unknown_score_frame"] = score_summary(split, A[:, 1])
    if len(set(sites)) > 1:
        e["by_site"] = {s: {"n": int((sites == s).sum()), "n_unknown": int(u[sites == s].sum()),
                            "unknown_ap": ap_score(u[sites == s], pu[sites == s]),
                            "unknown_auroc": auroc(pu[(sites == s) & (u == 1)], pu[(sites == s) & neg])}
                        for s in sorted(set(sites))}
    if C is not None:
        Cm = np.minimum.accumulate(C, axis=1)
        ns = np.array([int(r["n_species"]) for r in rs])
        e["count_levels"] = {f">={j + 1}": {"auroc": auroc(Cm[ns >= j + 1, j], Cm[ns < j + 1, j]),
                                            "mean_p_by_type": {t: float(Cm[types == t, j].mean())
                                                               for t in TYPES if (types == t).any()}}
                             for j in range(K)}
        if K >= 2:
            c2 = Cm[:, 1]
            e["shortcut_check_p_ge2"] = {
                "mean_E1": float(c2[types == "E1"].mean()), "mean_E2": float(c2[types == "E2"].mean()),
                "mean_E4": float(c2[types == "E4"].mean()) if (types == "E4").any() else None,
                "auroc_E4_vs_E1": auroc(c2[types == "E4"], c2[types == "E1"]),
                "auroc_E2_vs_E4": auroc(c2[types == "E2"], c2[types == "E4"]),
                "note": "E2 and E4 clips both hold >= 2 species. A count head that only counts known species gives "
                        "high P(>=2) on E2 and low on E4: auroc_E2_vs_E4 near 1 and auroc_E4_vs_E1 near 0.5."}
    return e


def save_atomic(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_history(history):
    with open(os.path.join(args.out, "history.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for h in history for k in h)))
        w.writeheader()
        w.writerows(history)


def test_checkpoint(path, suffix, rule):
    """Score a saved epoch on test with Jing's and our metrics (thresholds from dev); write files with `suffix`."""
    ck = torch.load(path, map_location=dev, weights_only=False)
    model.load_state_dict(ck["model_state"])
    dp, dc, _, _, da = predict("dev")
    tp, tc, tloss, tlk, ta = predict("test")
    jm = evaluate_predictions(data["test"]["Ym"], tp, ck["thresholds"], data["test"]["types"], known)
    jm.update(best_epoch=ck["epoch"], selection_rule=rule, epochs_run=len(ck["history"]), device=str(dev),
              n_train=len(Xtr), args=vars(args))
    json.dump(jm, open(os.path.join(args.out, f"test_metrics_jing{suffix}.json"), "w"), indent=2)
    om = our_evaluate.evaluate(rows["dev"], dp[:, :-1], dp[:, -1:], rows["test"], tp[:, :-1], tp[:, -1:], known,
                               "session")
    om.update(best_epoch=ck["epoch"], selection_rule=rule, test_loss=tloss, test_loss_known=tlk)
    json.dump(om, open(os.path.join(args.out, f"test_metrics_ours{suffix}.json"), "w"), indent=2)
    ex = {"epoch": ck["epoch"], "selection_rule": rule, "test": extras("test", tp, tc, ta),
          "dev": extras("dev", dp, dc, da)}
    json.dump(ex, open(os.path.join(args.out, f"test_extras{suffix}.json"), "w"), indent=2)
    with open(os.path.join(args.out, f"test_predictions{suffix}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "eval_type", "n_species"] + [f"p_{k}" for k in known] + ["p_unknown"]
                   + [f"p_ge{j}" for j in range(1, K + 1)] + ["p_unknown_clip", "p_unknown_frame"])
        for i, r in enumerate(rows["test"]):
            w.writerow([r["clip_id"], r["eval_type"], r["n_species"]] + [f"{v:.6g}" for v in tp[i]]
                       + ([f"{v:.6g}" for v in tc[i]] if K else []) + [f"{v:.6g}" for v in ta[i]])
    log(f"=== {rule}: epoch {ck['epoch']} ===")
    log(f"[Jing metrics] known macro-AP {jm['known_macro_average_precision']:.3f}, unknown AP "
        f"{jm['unknown_average_precision']:.3f}, unknown P {jm['unknown_precision']}, R {jm['unknown_recall']}")
    for e, gr in jm["groups"].items():
        log(f"  {e:5s} n={gr['num_samples']:4d} known exact {gr['known_exact_match_rate']}, joint exact "
            f"{gr['joint_exact_match_rate']}, unk recall {gr['unknown_recall']}, unk FA {gr['unknown_false_alarm_rate']}")
    log(f"[Our metrics] known macro-AP {om['known_macro_ap']:.3f} (CI {om['known_macro_ap_ci95'][0]:.3f}-"
        f"{om['known_macro_ap_ci95'][1]:.3f}); unknown AP {om['unknown_ap_head']:.3f}, 1-max p "
        f"{om['unknown_ap_1_minus_maxp']:.3f}")
    t = ex["test"]
    log(f"[Extras] unknown AUROC {t['unknown_auroc']} CI {t['unknown_auroc_ci95']}; unknown AP CI "
        f"{t['unknown_ap_ci95']}; E4 vs E2 AUROC {t['unknown_auroc_E4_vs_E2']}"
        + (f"; by site {json.dumps(t['by_site'])}" if "by_site" in t else "")
        + (f"; P(>=2) shortcut check {json.dumps(t['shortcut_check_p_ge2'])}" if "shortcut_check_p_ge2" in t else ""))
    if "unknown_score_frame" in t:
        log("[Unknown scores] main " + t["unknown_score_main"] + "; " + "; ".join(
            f"{n}: AP {t[f'unknown_score_{n}']['ap']}, AUROC {t[f'unknown_score_{n}']['auroc']}, E4 vs E2 "
            f"{t[f'unknown_score_{n}']['auroc_E4_vs_E2']}, E3 vs E1 {t[f'unknown_score_{n}']['auroc_E3_vs_E1']}"
            for n in ("clip", "frame")))


# ---- state, resume
g = torch.Generator().manual_seed(args.seed)
history, best, bad, steps, start = [], float("inf"), 0, 0, 1
cks = sorted(glob.glob(os.path.join(args.out, "ckpt_ep*.pt"))) if args.resume else []
if args.resume and not cks:
    log("--resume: no checkpoint found, starting fresh")
if cks:
    last = torch.load(cks[-1], map_location="cpu", weights_only=False)
    if (last.get("variant"), last.get("epochs"), last.get("dataset")) != (VARIANT, args.epochs, args.dataset):
        raise SystemExit(f"refusing to resume {cks[-1]}: written for variant {last.get('variant')}, epochs "
                         f"{last.get('epochs')}, dataset {last.get('dataset')}")
    a0 = last.get("args", {})
    changed = {k: (a0[k], getattr(args, k)) for k in ("rank_fn", "mix_p", "tmix_p", "mix_gain", "seed", "batch", "lr", "frame_w")
               if k in a0 and a0[k] != getattr(args, k)}
    if changed:
        raise SystemExit(f"refusing to resume {cks[-1]}: settings differ (checkpoint, now): {changed}")
    model.load_state_dict(last["model_state"])
    opt.load_state_dict(last["optimizer_state"])
    g.set_state(last["shuffle_generator_state"])
    gmix.set_state(last["mix_generator_state"])
    torch.set_rng_state(last["torch_rng_state"])
    if dev.type == "xpu" and last.get("xpu_rng_state") is not None:
        torch.xpu.set_rng_state(last["xpu_rng_state"])
    if dev.type == "cuda" and last.get("cuda_rng_state") is not None:
        torch.cuda.set_rng_state(last["cuda_rng_state"])
    np.random.set_state(last["numpy_rng_state"])
    if sampler is not None:
        sampler.rng.setstate(last["pair_sampler_rng_state"])
    history, best, bad, steps = last["history"], last["best"], last["bad"], last["steps"]
    start = last["epoch"] + 1
    log(f"resumed exactly from {os.path.basename(cks[-1])}: continuing at epoch {start}")
    del last

if args.eval_epoch is not None:
    test_checkpoint(os.path.join(args.out, f"ckpt_ep{args.eval_epoch:02d}.pt"), f"_ep{args.eval_epoch:02d}",
                    f"chosen epoch {args.eval_epoch}")
    log("done")
    sys.exit(0)

# ---- training
for epoch in range(start, args.epochs + 1):
    t0 = time.time()
    model.train()
    if sampler is not None:
        batches = [torch.tensor(b, dtype=torch.long) for b in sampler]
    else:
        perm = torch.randperm(len(Xtr), generator=g)
        batches = [perm[i:i + args.batch] for i in range(0, len(perm), args.batch)]
    tl, n, skipped, nmixed, rank_sum, pairs_seen, fl_sum = 0.0, 0, 0, 0, 0.0, 0, 0.0
    lr_start = lr_at((epoch - 1) * W_BATCHES)
    for b, idx in enumerate(batches):
        if args.max_batches and b >= args.max_batches:
            break
        for pg in opt.param_groups:
            pg["lr"] = lr_at((epoch - 1) * W_BATCHES + b)
        opt.zero_grad(set_to_none=True)
        finite, bl, bm, br = True, 0.0, 0, []
        for part in (idx.chunk(args.micro) if args.micro > 1 else [idx]):  # --micro: gradient accumulation
            loss, nm, rank = train_batch(part)
            if not torch.isfinite(loss):  # seen on the Arc GPU under memory pressure; weights are untouched
                finite = False
                break
            (loss * (len(part) / len(idx))).backward()
            bl += loss.item() * len(part)
            bm += nm
            if rank is not None:
                br.append(rank)
        if not finite:
            skipped += 1
            log(f"  nonfinite loss at epoch {epoch} batch {b}: skipped ({skipped} this epoch)")
            if skipped > 20:
                raise RuntimeError("Nonfinite loss")
            continue
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
        if not torch.isfinite(gnorm):  # finite loss, non-finite gradients: a step would poison weights and Adam state
            opt.zero_grad(set_to_none=True)
            skipped += 1
            log(f"  nonfinite gradients at epoch {epoch} batch {b}: skipped ({skipped} this epoch)")
            if skipped > 20:
                raise RuntimeError("Nonfinite loss")
            continue
        opt.step()
        steps += 1
        tl += bl
        n += len(idx)
        nmixed += bm
        if FRAME:
            fl_sum += FL_LAST[0].item() * len(idx)
        for rk, npairs in br:
            rank_sum += rk.item() * npairs
            pairs_seen += npairs
    if sampler is not None and not args.max_batches and pairs_seen != pair_audit["controlled_pairs"]:
        msg = f"epoch {epoch} saw {pairs_seen} of {pair_audit['controlled_pairs']} matched pairs"
        if not skipped:
            raise RuntimeError(msg)
        log("  " + msg + " (batches skipped)")
    t_train = time.time() - t0
    if dev.type == "xpu":  # free cached GPU memory between training and validation (shared-RAM GPU)
        torch.xpu.synchronize()
        torch.xpu.empty_cache()
    dp, dc, dloss, dlk, da = predict("dev")
    if dev.type == "xpu":
        torch.xpu.empty_cache()
        mem = f" gpu mem {torch.xpu.max_memory_reserved() / 1e9:.1f}GB peak"
        torch.xpu.reset_peak_memory_stats()
    else:
        mem = ""
    sel = select_validation_thresholds(data["dev"]["Ym"], dp, known)
    vm = calculate_metrics(data["dev"]["Ym"], dp, sel["thresholds"], data["dev"]["types"], known)
    diag = dev_diag(dp, dc, da)
    history.append({"epoch": epoch, "train_loss": tl / n, "validation_loss": dloss, "validation_loss_known": dlk,
                    "validation_loss_aux": dloss - dlk,
                    "validation_known_macro_ap": vm["known_macro_average_precision"],
                    "validation_unknown_ap": vm["unknown_average_precision"], **diag,
                    "steps": steps, "train_seconds": t_train, "seconds": time.time() - t0, "clips_per_s": n / t_train,
                    "lr_start": lr_start, "skipped_batches": skipped,
                    "mixed_fraction": nmixed / n if MIXING else None,
                    "train_rank_loss": rank_sum / pairs_seen if pairs_seen else None,
                    "pairs_seen": pairs_seen if sampler is not None else None,
                    **({"train_frame_loss": fl_sum / n} if FRAME else {})})
    improved = dloss < best
    if improved:
        best, bad = dloss, 0
    else:
        bad += 1
    ckpt = {"epoch": epoch, "model_state": model.state_dict(), "thresholds": sel["thresholds"],
            "threshold_selection": sel, "known_species": known, "variant": VARIANT, "dataset": args.dataset,
            "count_levels": K, "args": vars(args),
            # exact-resume state
            "optimizer_state": opt.state_dict(), "shuffle_generator_state": g.get_state(),
            "mix_generator_state": gmix.get_state(), "torch_rng_state": torch.get_rng_state(),
            "xpu_rng_state": torch.xpu.get_rng_state() if dev.type == "xpu" else None,
            "cuda_rng_state": torch.cuda.get_rng_state() if dev.type == "cuda" else None,
            "numpy_rng_state": np.random.get_state(),
            "pair_sampler_rng_state": sampler.rng.getstate() if sampler is not None else None,
            "history": history, "best": best, "bad": bad, "steps": steps, "epochs": args.epochs}
    save_atomic(ckpt, os.path.join(args.out, f"ckpt_ep{epoch:02d}.pt"))
    write_history(history)
    def f2(v):
        return "na" if v is None else f"{v:.2f}"
    extra = (" P>=2 E1/E2/E4 " + "/".join(f2(diag[f"dev_p_ge2_{t}"]) for t in ("E1", "E2", "E4")) if K >= 2 else
             " P>=1 empty/E3 " + "/".join(f2(diag[f"dev_p_ge1_{t}"]) for t in ("empty", "E3")) if K == 1 else
             f" rank {rank_sum / pairs_seen:.3f} ({pairs_seen} pairs)" if pairs_seen else "")
    log(f"epoch {epoch:2d} train {tl / n:.4f} val {dloss:.4f} (known {dlk:.4f}) val macro-AP "
        f"{vm['known_macro_average_precision']:.3f} val unk AP {vm['unknown_average_precision']:.3f} AUROC "
        f"{f2(diag['dev_unknown_auroc'])}"
        f"{extra}{f' frame loss {fl_sum / n:.4f}' if FRAME else ''} {time.time() - t0:.0f}s ({n / t_train:.0f} "
        f"clips/s){mem}{'  *best' if improved else ''} "
        f"lr {lr_start:.2e}{f' skipped {skipped}' if skipped else ''}")
    if args.stop_after_epoch is not None and epoch >= args.stop_after_epoch:
        log(f"stopping after epoch {epoch} (--stop_after_epoch)")
        logf.close()
        sys.exit(0)

# ---- test: what the val-loss/patience rule would pick, and the best val known macro-AP epoch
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
open(os.path.join(args.out, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
log("done")
