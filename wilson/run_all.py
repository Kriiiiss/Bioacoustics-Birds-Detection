"""Run the jobs of a job file one after another:  python run_all.py [jobs.txt] [--retries 3]

Each non-comment line of the job file: <script> <out_dir> <script arguments...>, for example
    run_v.py  results_hsn_m2_lin40  --dataset hsn --variant m2
A job whose out_dir holds DONE is skipped; a job that already has checkpoints (ckpt_epXX.pt) is continued with
--resume (exact resume: model, optimizer, LR position, RNG states and history). A job that fails is relaunched
with --resume up to --retries times, then recorded as failed, and the next job starts. The job file is re-read
after every job, so jobs can be appended while it runs. Running the same command again after an interruption
picks up where it stopped.

Each try's output goes to <out_dir>/stdout_try<N>.txt; a summary of every job is kept in run_all_status.json.
"""
import argparse, glob, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("jobs", nargs="?", default=os.path.join(HERE, "jobs.txt"))
ap.add_argument("--retries", type=int, default=3)
ap.add_argument("--python", default=sys.executable)
args = ap.parse_args()
STATUS = os.path.join(HERE, "run_all_status.json")
state = json.load(open(STATUS)) if os.path.exists(STATUS) else {}


def jobs():
    out = []
    for line in open(args.jobs):
        line = line.split("#", 1)[0].strip()
        if line:
            script, out_dir, *rest = line.split()
            out.append((script, out_dir, rest))
    return out


def done(out):
    return os.path.exists(os.path.join(HERE, out, "DONE"))


tried = set()
while True:
    pending = [j for j in jobs() if j[1] not in tried and not done(j[1])]
    if not pending:
        break
    script, out, rest = pending[0]
    tried.add(out)
    os.makedirs(os.path.join(HERE, out), exist_ok=True)
    t0, rc = time.time(), None
    for attempt in range(1, args.retries + 2):
        resume = ["--resume"] if glob.glob(os.path.join(HERE, out, "ckpt_ep*.pt")) else []
        cmd = [args.python, os.path.join(HERE, script)] + rest + ["--out", out] + resume
        n = len(glob.glob(os.path.join(HERE, out, "stdout_try*.txt"))) + 1
        print(f"[run_all] {time.strftime('%Y-%m-%d %H:%M:%S')} {out} try {attempt}: {' '.join(cmd[1:])}", flush=True)
        with open(os.path.join(HERE, out, f"stdout_try{n}.txt"), "w") as f:
            rc = subprocess.run(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT).returncode
        if rc == 0:
            if not done(out):  # run_replica.py does not write DONE itself
                open(os.path.join(HERE, out, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
            break
        print(f"[run_all] {out} try {attempt} exited with {rc}; see {out}/stdout_try{n}.txt", flush=True)
    state[out] = {"script": script, "args": rest, "ok": done(out), "tries": attempt, "returncode": rc,
                  "hours": round((time.time() - t0) / 3600, 2), "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(state, open(STATUS, "w"), indent=2)
    print(f"[run_all] {out}: {'done' if done(out) else 'FAILED'} after {state[out]['hours']} h", flush=True)
print("[run_all] no jobs left", flush=True)
