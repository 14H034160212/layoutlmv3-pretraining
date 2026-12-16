"""Two workers (GPU 3 and GPU 4) over results/paper_v1/plan.md. Waits for enough free memory, retries, skips finished runs."""
import json, os, subprocess, sys, threading, time
R = "/data/qbao775/layoutlmv3-pretraining"; O = f"{R}/results/paper_v1"; os.chdir(R)
WAIT_PID = int(sys.argv[1]) if len(sys.argv) > 1 else 0
DATA = {"adbuy": ("/data/qbao775/datasets/vrdu/adbuy_pages_hf", 2048),
        "registration": ("/data/qbao775/datasets/vrdu_registration/pages_hf", 1024),
        "realkie": ("/data/qbao775/datasets/realkie/fcc_invoices_pages_hf", 2048)}
MODEL = {"lilt": ["--model", "SCUT-DLVCLab/lilt-roberta-en-base", "--family", "lilt"],
         "large": ["--model", "microsoft/layoutlmv3-large"], "base": ["--model", "microsoft/layoutlmv3-base"]}
NEED = {("full", "base"): 14000, ("full", "large"): 30000, ("full", "lilt"): 30000}
jobs = [(m, d, c) for m in MODEL for d in DATA for c in ("truncate", "window", "full")]
lock = threading.Lock()

def log(*a):
    with lock:
        print(time.strftime("%m-%d %H:%M:%S"), *a, flush=True)

def free(g):
    r = subprocess.run(["nvidia-smi", "-i", str(g), "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return int(r.stdout.strip() or 0) if r.returncode == 0 else 0

def args(m, d, c):
    a = MODEL[m] + ["--attention", "lut"] * (m != "lilt")
    if c == "truncate":
        return a + ["--dynamic_padding"]
    if c == "window":
        return a + ["--long_docs", "window"]
    return a + ["--extend_positions", "--max_length", str(DATA[d][1]), "--dynamic_padding"] + ["--gradient_checkpointing"] * (m != "base")

def worker(g):
    while True:
        with lock:
            if not jobs:
                return
            job = jobs.pop(0)
        m, d, c = job; name = f"{d}_{m}_{c}"; out = f"{O}/{name}.json"
        if os.path.exists(out):
            log(name, "exists"); continue
        for attempt in range(1, 9):
            while free(g) < NEED.get((c, m), 18000):
                time.sleep(60)
            log(name, f"start gpu={g} attempt={attempt}")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), VRDU_PAGES=DATA[d][0], LAYOUTLMV3_WANDB_PROJECT="layoutlmv3-pretraining")
            with open(f"{O}/logs/{name}.log", "a") as f:
                rc = subprocess.run([".venv/bin/python", "scripts/finetune_funsd.py", "--task", "vrdu", "--protocol", "strict", "--seeds", "1", "2", "3", "4", "5",
                                     "--tags", "paper-v1", "long-docs", d, "--dump_dir", f"{O}/docs/{name}", "--out", out] + args(m, d, c), env=env, stdout=f, stderr=f).returncode
            if rc == 0 and os.path.exists(out):
                r = json.load(open(out)); log(name, "done", r["mean"], r["std"], r["f1"], r["minutes"], "min"); break
            log(name, "FAILED rc", rc); time.sleep(120)
        else:
            log(name, "GAVE UP")

while WAIT_PID and os.path.exists(f"/proc/{WAIT_PID}"):
    time.sleep(30)
log("queue starts,", len(jobs), "runs")
ts = [threading.Thread(target=worker, args=(g,)) for g in (3, 4)]
[t.start() for t in ts]; [t.join() for t in ts]
log("ALL_DONE")
