"""Seed reruns on Kaggle's GPU T4 x2: two runs per session, one on each T4.

Every run here is T4/fp16, seed 0 included, so the seed spread is measured on one hardware setup
and not mixed up with the L4/bf16 grid.

	python scripts/kaggle_seeds.py --list               # show the queue and the session pairs
	python scripts/kaggle_seeds.py --session 1          # train + eval that session's two runs
	python scripts/kaggle_seeds.py --runs lora_projector_s1   # or name runs yourself
	python scripts/kaggle_seeds.py --summary reports/qwen/nabirds   # mean ± std per cell, run at home

Outputs: results/qwen_nabirds_<cell>_t4_s<seed>/ (+ _eval/), and logs/<run>.log for each run.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

DATASET = "nabirds"
MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
SEEDS = [0, 1, 2]

# cell -> (method, location, rank or None for the backbones.py default)
CELLS = {
	"lora_projector": ("lora", "projector", None),       # r=112, 1,605,632
	"adapter_projector": ("adapter", "projector", None), # m=391, 1,603,975
	"lora_lm_mlp": ("lora", "lm_mlp", 2),                # r=2, 1,376,256
}

# Two runs per session, one per T4. Seed 1s first: with the L4 seed-0 results they give the
# earliest rough read. lora_lm_mlp s0 already ran on a T4, so it isn't repeated.
SESSIONS = {
	1: ["lora_projector_s1", "adapter_projector_s1"],
	2: ["lora_projector_s2", "adapter_projector_s2"],
	3: ["lora_lm_mlp_s1", "lora_lm_mlp_s2"],
	4: ["lora_projector_s0", "adapter_projector_s0"],
}


def parse_run(key):
	"""'lora_projector_s1' -> ('lora_projector', 1)"""
	cell, _, seed = key.rpartition("_s")
	if cell not in CELLS or not seed.isdigit():
		raise SystemExit(f"Unknown run '{key}'. Cells: {list(CELLS)}, as <cell>_s<seed>.")
	return cell, int(seed)


def run_name(cell, seed):
	return f"qwen_{DATASET}_{cell}_t4_s{seed}"


def commands(cell, seed):
	method, location, rank = CELLS[cell]
	run = run_name(cell, seed)
	train = [sys.executable, "scripts/train.py", "--dataset", DATASET, "--model-id", MODEL_ID,
		"--method", method, "--location", location, "--epochs", "2", "--seed", str(seed), "--run-name", run]
	if rank is not None:
		train += ["--rank", str(rank)]
	evaluate = [sys.executable, "scripts/evaluate.py", "--dataset", DATASET, "--model-id", MODEL_ID,
		"--adapter-path", f"results/{run}/adapter", "--run-name", f"{run}_eval"]
	return run, train, evaluate


def prefetch():
	"""Download the model and both splits once, so the two parallel runs don't race on the cache."""
	from huggingface_hub import snapshot_download

	from llava_peft.data import get_dataset
	from llava_peft.utils import setup_env

	setup_env()
	print("prefetch: model", flush=True)
	snapshot_download(MODEL_ID)
	spec = get_dataset(DATASET)
	for split in ("train", "test"):
		print(f"prefetch: {DATASET} {split}", flush=True)
		spec.load_raw(split)
	_ = spec.class_names


def launch(keys, smoke=False):
	"""Start each run on its own GPU (train, then eval), and wait for all of them."""
	Path("logs").mkdir(exist_ok=True)
	procs = []
	for gpu, key in enumerate(keys):
		cell, seed = parse_run(key)
		run, train, evaluate = commands(cell, seed)
		if smoke:
			run = f"smoke_{key}"
			train = train[:train.index("--epochs")] + ["--epochs", "1", "--limit", "50", "--val-fraction", "0",
				"--seed", str(seed), "--run-name", run] + train[train.index("--run-name") + 2:]
			evaluate = evaluate[:-4] + ["--adapter-path", f"results/{run}/adapter", "--limit", "50", "--run-name", f"{run}_eval"]
		# One shell per run: eval only starts if training succeeded
		script = f"{subprocess.list2cmdline(train)} && {subprocess.list2cmdline(evaluate)}"
		env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
		log = open(f"logs/{run}.log", "w")
		print(f"GPU {gpu}: {run}  (log: logs/{run}.log)", flush=True)
		procs.append((run, subprocess.Popen(script, shell=True, env=env, stdout=log, stderr=subprocess.STDOUT), log))

	start = time.time()
	while any(p.poll() is None for _, p, _ in procs):
		time.sleep(300)
		hours = (time.time() - start) / 3600
		for run, p, _ in procs:
			state = "running" if p.poll() is None else f"exit {p.returncode}"
			print(f"[{hours:4.1f} h] {run}: {state} | {last_line(f'logs/{run}.log')}", flush=True)

	for run, p, log in procs:
		log.close()
		status = "ok" if p.returncode == 0 else f"FAILED (exit {p.returncode}), see logs/{run}.log"
		print(f"{run}: {status}", flush=True)
		metrics = Path(f"results/{run}_eval/metrics.json")
		if metrics.exists():
			print(f"  top1 = {json.loads(metrics.read_text())['metrics']['top1']:.4f}")
	return all(p.returncode == 0 for _, p, _ in procs)


def last_line(path):
	try:
		lines = Path(path).read_text(errors="replace").replace("\r", "\n").strip().splitlines()
		return lines[-1][-120:] if lines else ""
	except FileNotFoundError:
		return ""


def top1(folder):
	path = folder / "eval" / "metrics.json"
	return json.loads(path.read_text())["metrics"]["top1"] * 100 if path.exists() else None


def gpu(folder):
	path = folder / "train_metrics.json"
	return json.loads(path.read_text()).get("gpu_name") or "" if path.exists() else ""


def summary(root):
	"""Mean ± std of top-1 per cell, from <root>/<cell>_t4_s<seed>/eval/metrics.json.

	The original grid's <root>/<cell>/ counts as seed 0 if it trained on a T4 (lora_lm_mlp did).
	Otherwise it's shown on its own as the L4 reference.
	"""
	root = Path(root)
	print("| Cell | T4 top-1 per seed | T4 mean ± std | Original seed 0 |")
	print("|---|---|---|---|")
	for cell in CELLS:
		original = root / cell
		found = {}
		for seed in SEEDS:
			value = top1(root / f"{cell}_t4_s{seed}")
			if value is None and seed == 0 and "T4" in gpu(original):
				value = top1(original)
			if value is not None:
				found[seed] = value
		reference = top1(original)
		reference = f"{reference:.1f}% ({gpu(original).replace('NVIDIA ', '') or '?'})" if reference is not None else ""
		if not found:
			print(f"| {cell} | none yet | | {reference} |")
			continue
		values = list(found.values())
		spread = f" ± {statistics.stdev(values):.1f}" if len(values) > 1 else ""
		per_seed = ", ".join(f"s{s}: {v:.1f}%" for s, v in found.items())
		print(f"| {cell} | {per_seed} | {statistics.mean(values):.1f}%{spread} (n={len(values)}) | {reference} |")


def main():
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	group = parser.add_mutually_exclusive_group(required=True)
	group.add_argument("--list", action="store_true")
	group.add_argument("--session", type=int, choices=list(SESSIONS))
	group.add_argument("--runs", nargs="+", help="e.g. lora_projector_s1 adapter_projector_s1 (one per GPU)")
	group.add_argument("--summary", metavar="ROOT")
	parser.add_argument("--smoke", action="store_true", help="50 images, 1 epoch, to check both GPUs work")
	parser.add_argument("--no-prefetch", action="store_true")
	args = parser.parse_args()

	if args.list:
		for n, keys in SESSIONS.items():
			print(f"session {n}: " + ", ".join(run_name(*parse_run(k)) for k in keys))
		return
	if args.summary:
		summary(args.summary)
		return

	keys = SESSIONS[args.session] if args.session else args.runs
	for key in keys:
		parse_run(key)
	import torch
	if len(keys) > torch.cuda.device_count():
		raise SystemExit(f"{len(keys)} runs but {torch.cuda.device_count()} GPU(s). Pick GPU T4 x2 in Session options.")
	if not args.no_prefetch:
		prefetch()
	sys.exit(0 if launch(keys, smoke=args.smoke) else 1)


if __name__ == "__main__":
	main()
