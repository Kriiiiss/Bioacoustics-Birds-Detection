"""Write report.html: per run in jobs.txt, the loss curves (train vs val), validation known macro-AP and dev
Unknown AP per epoch, a summary table (test numbers once a run is DONE) and a table of each run next to its frame
twin (the same run with --frame_w). Plain inline SVG, no matplotlib.
Usage: python report.py [jobs.txt]"""
import csv, html, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
W, H, PL, PR, PT, PB = 360, 200, 46, 12, 26, 30


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def chart(title, ep, series, mark=None, fmt="{:.3f}"):
    """series: list of (label, css var, values); one y-axis; mark = (epoch, text) labels a chosen epoch."""
    vals = [v for _, _, s in series for v in s if v is not None]
    if not vals:
        return ""
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * 0.08 or 0.01
    lo, hi = lo - pad, hi + pad
    e0, e1 = min(ep), max(max(ep), 2)
    X = lambda e: PL + (e - e0) / max(e1 - e0, 1) * (W - PL - PR)
    Y = lambda v: PT + (hi - v) / (hi - lo) * (H - PT - PB)
    out = [f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{html.escape(title)}">',
           f'<text x="{PL}" y="16" class="t">{html.escape(title)}</text>']
    for i in range(5):  # recessive grid + y ticks
        v = lo + (hi - lo) * i / 4
        out.append(f'<line x1="{PL}" x2="{W - PR}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="g"/>'
                   f'<text x="{PL - 4}" y="{Y(v) + 3:.1f}" class="a" text-anchor="end">{fmt.format(v)}</text>')
    for e in sorted({e0, e1, *range(10, e1 + 1, 10)}):
        out.append(f'<text x="{X(e):.1f}" y="{H - 12}" class="a" text-anchor="middle">{e}</text>')
    out.append(f'<text x="{W - PR}" y="{H - 1}" class="a" text-anchor="end">epoch</text>')
    for label, var, s in series:
        pts = " ".join(f"{X(e):.1f},{Y(v):.1f}" for e, v in zip(ep, s) if v is not None)
        out.append(f'<polyline points="{pts}" fill="none" stroke="var({var})" stroke-width="2" '
                   f'stroke-linejoin="round" stroke-linecap="round"/>')
        for e, v in zip(ep, s):  # hover targets bigger than the mark
            if v is not None:
                out.append(f'<circle cx="{X(e):.1f}" cy="{Y(v):.1f}" r="6" fill="transparent">'
                           f'<title>{html.escape(label)} - epoch {e}: {fmt.format(v)}</title></circle>')
    if mark is not None:
        e, v, text = mark
        out.append(f'<circle cx="{X(e):.1f}" cy="{Y(v):.1f}" r="4" fill="var(--surface)" stroke="var(--text)" '
                   f'stroke-width="2"/><text x="{min(X(e), W - PR - 60):.1f}" y="{Y(v) - 8:.1f}" class="a">'
                   f'{html.escape(text)}</text>')
    if len(series) > 1:  # legend
        x = PL + 120
        for label, var, _ in series:
            out.append(f'<line x1="{x}" x2="{x + 14}" y1="12" y2="12" stroke="var({var})" stroke-width="2"/>'
                       f'<text x="{x + 18}" y="16" class="a">{html.escape(label)}</text>')
            x += 18 + 7 * len(label) + 12
    out.append("</svg>")
    return "".join(out)


def auroc(pos, neg):
    """Chance a random positive outscores a random negative, ties half (average ranks, as in run_v.py)."""
    if not pos or not neg:
        return None
    s, rank, i = sorted(pos + neg), {}, 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]:
            j += 1
        rank[s[i]] = (i + 1 + j) / 2
        i = j
    return (sum(rank[v] for v in pos) - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def f3(v):
    return "na" if v is None else f"{v:.3f}"


def test_numbers(d, suffix):
    """-> (main: known AP / Unknown AP / AUROC / E4 vs E2 / E3 vs E1 (ep), other Unknown score: AP / AUROC /
    E4 vs E2 / E3 vs E1, name of the other score), from our evaluate.py, the predictions and the score summaries."""
    try:
        om = json.load(open(os.path.join(d, f"test_metrics_ours{suffix}.json")))
        pr = list(csv.DictReader(open(os.path.join(d, f"test_predictions{suffix}.csv"))))
        pu = lambda t, col="p_unknown": [float(x[col]) for x in pr if x["eval_type"] in t]
        unk = ("E3", "E4")
        main = (f"{om['known_macro_ap']:.3f} / {om['unknown_ap_head']:.3f} / "
                f"{f3(auroc(pu(unk), pu(('empty', 'E1', 'E2'))))} / {f3(auroc(pu(('E4',)), pu(('E2',))))} / "
                f"{f3(auroc(pu(('E3',)), pu(('E1',))))} (ep {om['best_epoch']})")
        other, name = "", ""
        for fn, key in ((f"test_extras{suffix}.json", "test"), (f"test_unknown_scores{suffix}.json", None)):
            p = os.path.join(d, fn)
            if os.path.exists(p):
                s = json.load(open(p))
                s = s[key] if key else s
                if "unknown_score_frame" in s:
                    name = "clip" if s["unknown_score_main"].startswith("frame") else "frame"
                    o = s[f"unknown_score_{name}"]
                    other = (f"{f3(o['ap'])} / {f3(o['auroc'])} / {f3(o['auroc_E4_vs_E2'])} / "
                             f"{f3(o['auroc_E3_vs_E1'])}")
        return main, other, name
    except (OSError, KeyError, TypeError, ValueError):
        return "", "", ""


runs, frame_w = [], {}
for line in open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "jobs.txt")):
    line = line.split("#", 1)[0].strip()
    if line:
        a = line.split()
        runs.append(a[1])
        frame_w[a[1]] = float(a[a.index("--frame_w") + 1]) if "--frame_w" in a else 0.0
rows, panels, tests = [], [], {}
for r in runs:
    d = os.path.join(HERE, r)
    hp = os.path.join(d, "history.csv")
    if not os.path.exists(hp):
        rows.append(f"<tr><td>{r}</td><td>not started</td>" + "<td></td>" * 6 + "</tr>")
        continue
    h = list(csv.DictReader(open(hp)))
    ep = [int(x["epoch"]) for x in h]
    tr, vl = [fnum(x["train_loss"]) for x in h], [fnum(x["validation_loss"]) for x in h]
    if frame_w[r]:  # train loss without the frame loss, comparable with the (clip-only) val loss
        tr = [None if t is None or fnum(x.get("train_frame_loss")) is None else t - frame_w[r] * fnum(x["train_frame_loss"])
              for t, x in zip(tr, h)]
    kap, uap = [fnum(x["validation_known_macro_ap"]) for x in h], [fnum(x["validation_unknown_ap"]) for x in h]
    i_l = min(range(len(h)), key=lambda i: vl[i])
    i_k = max(range(len(h)), key=lambda i: kap[i])
    i_u = max(range(len(h)), key=lambda i: uap[i])
    status = "DONE" if os.path.exists(os.path.join(d, "DONE")) else f"running / stopped at epoch {ep[-1]}"
    tests[r] = test_numbers(d, "_valap")
    rows.append(f"<tr><td>{r}</td><td>{status}</td><td>{len(h)}</td><td>{vl[i_l]:.4f} (ep {ep[i_l]})</td>"
                f"<td>{kap[i_k]:.3f} (ep {ep[i_k]})</td><td>{uap[i_u]:.3f} (ep {ep[i_u]})</td>"
                f"<td>{tests[r][0]}</td><td>{tests[r][1] and tests[r][2] + ': ' + tests[r][1]}</td></tr>")
    aux = "count-level BCE" if "_v" in r else "Unknown BCE"
    fr = (f"; train curve without the frame loss (last epoch frame loss {fnum(h[-1].get('train_frame_loss')):.4f})"
          if frame_w[r] and fnum(h[-1].get("train_frame_loss")) is not None else "")
    panels.append(f"<h2>{r}</h2><p class='n'>val loss = known BCE + {aux} (clip level){fr}; "
                  f"last epoch took {fnum(h[-1]['seconds']):.0f} s</p><div class='row'>"
                  + chart("Loss", ep, [("train", "--s1", tr), ("val", "--s2", vl)],
                          (ep[i_l], vl[i_l], f"min val ep {ep[i_l]}"), "{:.3f}")
                  + chart("Validation known macro-AP", ep, [("val known macro-AP", "--s1", kap)],
                          (ep[i_k], kap[i_k], f"best ep {ep[i_k]}"))
                  + chart("Dev Unknown AP", ep, [("dev Unknown AP", "--s1", uap)],
                          (ep[i_u], uap[i_u], f"best ep {ep[i_u]}"))
                  + "</div>")
pairs = [f"<tr><td>{r}</td><td>{tests.get(r, ('',))[0]}</td><td>{tests.get(t, ('',))[0]}</td></tr>"
         for r in runs for t in runs if not frame_w[r] and frame_w[t] and t == r.replace("_lin40", "_frame_lin40")]
page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Wilson's runs</title><style>
.viz-root {{ color-scheme: light; --surface: #ffffff; --text: #191919; --text2: #666666; --grid: #e6e6e6;
  --s1: #257de0; --s2: #f47230; }}
@media (prefers-color-scheme: dark) {{ .viz-root {{ color-scheme: dark; --surface: #191919; --text: #efefef;
  --text2: #9c9c9c; --grid: #333333; --s1: #338ced; --s2: #e76624; }} }}
body {{ margin: 0; }} .viz-root {{ background: var(--surface); color: var(--text); font: 13px system-ui, sans-serif;
  padding: 16px 20px; min-height: 100vh; }}
table {{ border-collapse: collapse; }} td, th {{ padding: 4px 10px; border-bottom: 1px solid var(--grid);
  text-align: left; }} th {{ color: var(--text2); font-weight: 600; }}
h2 {{ font-size: 14px; margin: 22px 0 2px; }} .n {{ color: var(--text2); margin: 0 0 6px; }}
.row {{ display: flex; flex-wrap: wrap; gap: 8px; }} .t {{ fill: var(--text); font-size: 12px; font-weight: 600; }}
.a {{ fill: var(--text2); font-size: 10px; }} .g {{ stroke: var(--grid); stroke-width: 1; }}
</style></head><body><div class="viz-root"><h1 style="font-size:16px">Wilson's runs (40 epochs, warmup + linear;
SlimCNN for M1/M1.5, ImprovedBirdCNN otherwise)</h1><p class="n">Updated {time.strftime("%Y-%m-%d %H:%M")}. Test = known macro-AP /
Unknown AP / Unknown AUROC / Unknown AUROC E4 vs E2 / Unknown AUROC E3 vs E1 at the best-val-macro-AP epoch (our
evaluate.py and the test predictions). Other Unknown score = the second score of the same model: max over the
31 frames in a run without frame loss, the clip-level score in a frame twin. E1 = one known species, E2 = two or more known, E3 = unknown species only, E4 = known + unknown.
Per-epoch numbers are on dev.</p>
<table><tr><th>Run</th><th>Status</th><th>Epochs</th><th>Min val loss</th><th>Best val known AP</th>
<th>Best dev Unknown AP</th><th>Test (best val AP epoch)</th><th>Other Unknown score: AP / AUROC / E4 vs E2 /
E3 vs E1</th></tr>{''.join(rows)}</table>
<h2>Each run next to its frame twin</h2><p class="n">Test numbers as above (main Unknown score: clip-level in the
run, max over the 31 frames in its frame twin).</p>
<table><tr><th>Run</th><th>Without frame loss</th><th>With frame loss (frame twin)</th></tr>{''.join(pairs)}</table>
{''.join(panels)}
</div></body></html>"""
open(os.path.join(HERE, "report.html"), "w", encoding="utf-8").write(page)
print("wrote", os.path.join(HERE, "report.html"))
