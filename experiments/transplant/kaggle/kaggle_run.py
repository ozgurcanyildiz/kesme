"""Kaggle entry point: run both arms side by side on a 2×T4 machine, one arm per GPU.

The dataset (prepare.sh) holds train.parquet, val.parquet, the eval tasks, kesme-tr-32k/ and transplant.py.
Logs land in /kaggle/working/<arm>/log.jsonl.
"""

import glob
import os
import subprocess
import sys
import threading

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tiktoken", "transformers>=4.51,<5"], check=True)

data = os.path.dirname(glob.glob("/kaggle/input/**/transplant.py", recursive=True)[0])
hours = float(os.environ.get("HOURS", "10.5"))
common = ["--data", data, "--train-bytes", os.environ.get("TRAIN_BYTES", "160e6"), "--time-limit", str(hours * 3600)]
arms = {
    # the control keeps its trained embeddings: no embedding-only phase, one learning rate
    "qwen": ["--embed-frac", "0", "--embed-lr", "5e-5"],
    "kesme": ["--embed-frac", "0.1", "--embed-lr", "1e-3", "--save"],
}
procs = []


def pump(arm: str, proc: subprocess.Popen, path: str) -> None:
    """Copy a child's output to its file and, prefixed, to the kernel log (readable while it runs)."""
    with open(path, "w") as f:
        for line in proc.stdout:
            f.write(line)
            f.flush()
            print(f"[{arm}] {line}", end="", flush=True)


threads = []
for gpu, (arm, extra) in enumerate(arms.items()):
    out = f"/kaggle/working/{arm}"
    os.makedirs(out, exist_ok=True)
    cmd = [sys.executable, f"{data}/transplant.py", "--arm", arm, "--out", out, "--device", "cuda:0", *common, *extra]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    procs.append(proc)
    threads.append(threading.Thread(target=pump, args=(arm, proc, f"{out}/stdout.txt")))
    threads[-1].start()
codes = [p.wait() for p in procs]
for t in threads:
    t.join()
sys.exit(max(codes))
