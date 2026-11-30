"""Approach A from engram.md: one long LoRA run on the LM MLPs, saving the adapter every epoch.

Runs on Kaggle's GPU T4 x2. GPU 0 trains. GPU 1 evaluates each epoch_<n>/ checkpoint on a fixed
3,000-image test subset as soon as it's saved. When training ends, GPU 0 runs the full test set on the
final adapter. All runs use fixed alpha (not 2 * rank).

	python scripts/engram_a.py --smoke        # 50 images, 2 epochs, to check both GPUs and the watcher
	python scripts/engram_a.py                # the real run (~9-10 h on T4 x2)
	python scripts/engram_a.py --summary      # epoch | val loss | subset top-1 table (run at home too)

Outputs (results/ is gitignored):
	results/<RUN>/                      train_metrics.json, adapter/, epoch_1/ ... epoch_<EPOCHS>/
	results/<RUN>_epoch<n>_sub3k/       subset eval of each checkpoint
	results/<RUN>_eval/                 full test-set eval of the final adapter
	logs/<name>.log                     one log per process
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

DATASET = "nabirds"
MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
LOCATION = "lm_mlp"
RANK = 2
ALPHA = 4          # fixed: the same alpha as the 2-epoch lora_lm_mlp reference (r2, a4)
EPOCHS = 4
SEED = 0
SUBSET = 3000      # evaluate.py --limit draws the same seeded subset every time
POLL_SECONDS = 60

RUN = f"qwen_{DATASET}_lmmlp_r{RANK}_a{ALPHA}_e{EPOCHS}"
RESULTS = Path("results")


def train_cmd(run, epochs, smoke):
	cmd = [sys.executable, "scripts/train.py", "--dataset", DATASET, "--model-id", MODEL_ID,
		"--method", "lora", "--location", LOCATION, "--rank", str(RANK), "--lora-alpha", str(ALPHA),
		"--epochs", str(epochs), "--seed", str(SEED), "--save-every-epoch", "--run-name", run]
	if smoke:
		cmd += ["--limit", "50", "--val-fraction", "0.2"]
	return cmd


def eval_cmd(adapter, run_name, limit):
	cmd = [sys.executable, "scripts/evaluate.py", "--dataset", DATASET, "--model-id", MODEL_ID,
		"--adapter-path", str(adapter), "--run-name", run_name]
	if limit is not None:
		cmd += ["--limit", str(limit)]
	return cmd


def start(cmd, gpu, log_name):
	Path("logs").mkdir(exist_ok=True)
	log = open(f"logs/{log_name}.log", "w")
	env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
	print(f"GPU {gpu}: {log_name}  (log: logs/{log_name}.log)", flush=True)
	return subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log


def prefetch():
	"""Download the model and both splits once, so the two processes don't race on the cache."""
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


def run_all(smoke):
	run = f"smoke_{RUN}" if smoke else RUN
	epochs = 2 if smoke else EPOCHS
	subset = 20 if smoke else SUBSET
	full_limit = 20 if smoke else None

	train, train_log = start(train_cmd(run, epochs, smoke), 0, run)
	pending = list(range(1, epochs + 1))   # checkpoints not yet evaluated
	sub = None                              # (epoch, proc, log) of the subset eval on GPU 1
	full = None                             # (proc, log) of the full eval on GPU 0
	failed = []
	t0 = time.time()

	while True:
		train_done = train.poll() is not None

		# GPU 1: evaluate the next checkpoint once its folder exists (the rename makes it complete)
		if sub and sub[1].poll() is not None:
			sub[2].close()
			if sub[1].returncode != 0:
				failed.append(f"subset eval epoch {sub[0]}")
			sub = None
		if sub is None and pending and (RESULTS / run / f"epoch_{pending[0]}").exists():
			n = pending.pop(0)
			name = f"{run}_epoch{n}_sub3k"
			proc, log = start(eval_cmd(RESULTS / run / f"epoch_{n}", name, subset), 1, name)
			sub = (n, proc, log)

		# GPU 0: full test set on the final adapter once training has finished
		if train_done and full is None:
			train_log.close()
			if train.returncode == 0:
				proc, log = start(eval_cmd(RESULTS / run / "adapter", f"{run}_eval", full_limit), 0, f"{run}_eval")
				full = (proc, log)
			else:
				failed.append(f"training (exit {train.returncode})")
				full = (None, None)
				# Still evaluate the checkpoints that were saved before the crash
				pending = [n for n in pending if (RESULTS / run / f"epoch_{n}").exists()]

		full_done = full is not None and (full[0] is None or full[0].poll() is not None)
		if train_done and full_done and sub is None and not pending:
			break

		time.sleep(5 if smoke else POLL_SECONDS)
		if not smoke and int(time.time() - t0) % 1800 < POLL_SECONDS:
			print(f"[{(time.time() - t0) / 3600:4.1f} h] training: {'done' if train_done else 'running'}, "
				f"checkpoints left to eval: {pending}", flush=True)

	if full and full[0] is not None:
		full[1].close()
		if full[0].returncode != 0:
			failed.append("full eval")

	summary(run, epochs)
	if failed:
		print("FAILED: " + ", ".join(failed) + " (see logs/)", flush=True)
	return not failed


def read_json(path):
	return json.loads(path.read_text()) if path.exists() else None


def summary(run=RUN, epochs=EPOCHS):
	"""Epoch | val loss | subset top-1 | full top-1, from results/."""
	train = read_json(RESULTS / run / "train_metrics.json")
	val = {v["epoch"]: v["val_loss"] for v in (train or {}).get("val_history", [])}
	print(f"\n{run}: lora {LOCATION} r={RANK} alpha={ALPHA}, {epochs} epochs, one cosine schedule")
	print("(checkpoints before the last are mid-schedule, not decayed: see engram.md)\n")
	print(f"| Epoch | Val loss | Top-1, {SUBSET} test subset | Top-1, full test |")
	print("|---|---|---|---|")
	full = read_json(RESULTS / f"{run}_eval" / "metrics.json")
	for n in range(1, epochs + 1):
		sub = read_json(RESULTS / f"{run}_epoch{n}_sub3k" / "metrics.json")
		sub_top1 = f"{sub['metrics']['top1'] * 100:.1f}%" if sub else ""
		full_top1 = f"{full['metrics']['top1'] * 100:.1f}%" if full and n == epochs else ""
		val_loss = f"{val[n]:.4f}" if n in val else ""
		print(f"| {n} | {val_loss} | {sub_top1} | {full_top1} |")


def main():
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--smoke", action="store_true", help="50 images, 2 epochs, 20-image evals")
	parser.add_argument("--summary", action="store_true", help="print the results table and exit")
	parser.add_argument("--no-prefetch", action="store_true")
	args = parser.parse_args()

	if args.summary:
		summary()
		return

	import torch
	if torch.cuda.device_count() < 2:
		raise SystemExit(f"Needs 2 GPUs, found {torch.cuda.device_count()}. Pick GPU T4 x2 in Session options.")
	if not args.no_prefetch:
		prefetch()
	sys.exit(0 if run_all(args.smoke) else 1)


if __name__ == "__main__":
	main()
