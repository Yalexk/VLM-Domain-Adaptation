# Llava-domain-adaptation

An introductory study of parameter-efficient fine-tuning (PEFT) for fine-grained visual classification with vision-language models. I compared LoRA and bottleneck adapters, measured both accuracy and compute cost, and asked *where* in the model adaptation helps most: the vision encoder, the vision-to-language projector, or the language model. The compute budget for this project was a $50 USD Google Cloud credits coupon, obtained through the KU Computer Science Faculty.

**Project Summary**

- **Fine-tuning transforms fine-grained accuracy.** Qwen3-VL-2B goes from 31.4% zero-shot to 71–80% top-1 on NABirds (404 species) with ~1.5M trainable parameters, under 0.1% of the model.
- **At a matched budget, LoRA matched or beat bottleneck adapters at every location.** It led by about 5 points in the vision encoder and projector, and tied in the language model.
- **LoRA was much less sensitive to placement than adapters.** LoRA spanned 75.3–76.7% across the three locations, adapters 70.8–75.2%.
- **Which sublayer you adapt mattered as much as where.** LoRA on the language model's MLPs was the best run overall at 79.6%, 4.3 points above LoRA on its attention layers.

Domain Tested:

| Name    | Dataset                                                                        | Classes | Train / Test |
|---------|--------------------------------------------------------------------------------|---------|--------------|
| `nabirds` | [NABirds](https://huggingface.co/datasets/zguo0525/nabirds-dataset)          | 404     | 23,929 / 24,633 |

NABirds labels each photo with one of 555 *visual categories*, a species plus a plumage variant such as `Red-winged Blackbird (Female/juvenile)`. The loader collapses these to the 404 species, so the task matches CUB: name the species, not its sex or age. It's ~10GB on the hub, so make sure `HF_HOME` has ~20GB free for the download plus the prepared cache. The original dataset's terms limit it to non-commercial research use.

Backbones (pick one with `--model-id`):

| `--model-id`                  | Params | Status |
|-------------------------------|--------|--------|
| `Qwen/Qwen3-VL-2B-Instruct`   | 2.1B   | the method × location grid on NABirds, in `reports/qwen/nabirds/` |

Stanford Cars has a loader and Stanford Dogs a stub, but neither was trained on before the compute budget ran out.

## Methods and locations

Each run picks a method (`--method lora` or `--method adapter`) and where to put it (`--location vision`, `projector` or `lm`). Everything else stays frozen. Sizes are chosen so every cell trains the same number of parameters (~1.6M on Qwen3-VL-2B), which means differences between cells come from placement, not budget.

![PEFT methods by location](reports/peft_architectures.png)

*Diagram generated using AI*

| Qwen3-VL-2B | Vision encoder | Projector (merger) | Language model |
|---|---|---|---|
| **LoRA** | qkv + proj, r=11: 1,622,016 | fc1 + fc2, r=112: 1,605,632 | q/k/v/o, r=4: 1,605,632 |
| **Adapter** | after each ViT MLP, m=32: 1,598,208 | on the merger output, m=391: 1,603,975 | after each MLP, m=13: 1,548,652 |

- **LoRA** adds a low-rank update `(α/r)·BAx` to existing linear layers. α defaults to 2r, so the update scale stays the same at every rank.
- **Adapter** inserts a new bottleneck block `x + up(GELU(down(x)))` with `up` initialised to zero, so training starts from the unchanged base model. It's the same block at every location; only its width changes.

Targets and matched sizes for each backbone live in `src/llava_peft/backbones.py`. Qwen3-VL also has three *DeepStack* paths that carry vision-encoder features straight into the first LM layers, skipping the merger. Vision-encoder edits reach them; projector edits don't.

## Results

All runs: 2 epochs, lr 2e-4, effective batch 16, 10% of train held out for validation. **Top-1** is closed-set accuracy: each generated answer is mapped to its nearest class name. Cosine similarity alone wasn't trustworthy, since a wrong species embeds close to the right one. The full per-run table (exact match, ambiguity rate, validation loss, timings) is in [RESULTS.md](RESULTS.md), and raw metrics and predictions are in `reports/`.

### Qwen3-VL-2B on NABirds (404 species, 24,633 test images)

Zero-shot: **31.4%** top-1. Most runs were trained on an NVIDIA L4 in bf16. Runs marked † used a Kaggle T4 in fp16.

**Method × location at a matched budget (~1.6M trainable params):**

| Top-1 | Vision encoder | Projector (merger) | Language model |
|---|---|---|---|
| **LoRA** | 76.1% | **76.7%** | 75.3% |
| **Adapter** | 70.8% | 72.2% | 75.2% |
| LoRA − adapter | +5.3 | +4.5 | +0.2 |

**Sublayer: LoRA on attention vs MLP, at a similar budget:**

| Location | Attention | MLP | Difference |
|---|---|---|---|
| Language model | 75.3% (q/k/v/o, r=4, 1.61M) | **79.6%**† (gate/up/down, r=2, 1.38M) | +4.3 |
| Vision encoder | 76.1% (qkv/proj, r=11, 1.62M) | 74.5%† (fc1/fc2, r=7, 1.72M) | −1.6 |

**Same-rank control: LoRA at r=4 everywhere.** This tests whether the budget or the rank drives the result:

| Location | r=4 params | r=4 top-1 | Matched-budget top-1 |
|---|---|---|---|
| Language model | 1,605,632 | 75.3% | 75.3% (same run) |
| Vision encoder | 589,824 | 65.7% | 76.1% (r=11) |
| Projector | 57,344 | 52.2% | 76.7% (r=112) |

**Seed reruns** (seed 1, on a T4†) of the two projector cells:

| Cell | Seed 0 (L4) | Seed 1 (T4) | Δ |
|---|---|---|---|
| LoRA, projector | 76.7% | 76.5% | −0.2 |
| Adapter, projector | 72.2% | 72.4% | +0.3 |

**Compute** (L4 runs, matched budget):

| Location | Train time, LoRA / adapter | Train peak memory | Eval s/img, LoRA / adapter (zero-shot: 0.119) |
|---|---|---|---|
| Projector | 1.25 h / 1.24 h | 6.2 GB | 0.116 / 0.116 |
| Language model | 1.49 h / 1.33 h | 6.2 GB | 0.149 / 0.123 |
| Vision encoder | 2.08 h / 1.86 h | 6.4 GB | 0.125 / 0.116 |

Eval peak memory was 4.5 GB for every run.

## What I found

**PEFT closes most of the fine-grained gap cheaply.** The base model knows what a bird is but can't name the species. A ~1.5M-parameter update, two epochs, and a 6 GB training footprint more than doubled Qwen's accuracy. Every matched-budget cell landed between 71% and 77%, against a 31% baseline.

**LoRA was the more robust choice.** At the same parameter count it was never worse than the bottleneck adapter, and it was clearly better wherever the adapter had to act on visual features (vision encoder, projector). The two seed reruns moved by only 0.2–0.3 points, so the ~5-point gaps are well outside run-to-run noise. The 0.2-point gap in the language model is within it. One likely reason: LoRA modifies existing weights inside every targeted layer, while an adapter adds one block per layer, or only one block in total at the projector. With a fixed budget, LoRA spreads its parameters across more of the computation.

**Placement mattered less than expected for LoRA, and more for adapters.** LoRA's three locations were within 1.4 points of each other. The adapter lost 4.4 points by moving from the language model to the vision encoder.

**The budget per location matters more than the rank.** At r=4 everywhere, the projector has only 57k parameters and collapses to 52.2%. Given the same 1.6M budget (r=112), it becomes the best LoRA cell. Comparing locations at equal rank would have suggested "never adapt the projector", which is wrong. Caveat: these r=4 runs used α = 2r, so a lower rank also meant a smaller effective step size (see Limitations).

**Within a location, the sublayer matters.** In the language model, LoRA on the MLPs (79.6%) beat LoRA on attention (75.3%) with fewer parameters. One reading is that species knowledge behaves like a fact lookup, and MLPs are often described as the model's key-value memory. In the vision encoder the effect reversed (−1.6). Both MLP runs were on T4 hardware and single seeds, so treat the size of these differences as provisional.

**Compute differences come mostly from where gradients have to flow.** Peak training memory was almost the same for every cell (6.2–6.4 GB), because frozen weights and activations dominate it. Training time scaled with how much of the network backprop had to pass through. Vision-encoder cells took 50–65% longer than projector cells, since gradients must flow through the language model and the ViT. At inference, unmerged LoRA in the language model added ~25% latency over zero-shot. Adapters and projector/vision LoRA added essentially none. LoRA can be merged into the base weights after training to remove that overhead.

## Limitations

- **One seed per cell**, except the two projector reruns. Those suggest ±0.3-point noise, but that's two data points.
- **Mixed hardware.** † runs were on a T4 in fp16, the rest on an L4 in bf16. Their wall-clock times aren't comparable, and the precision change may shift accuracy slightly.
- **No per-method tuning.** Every run used lr 2e-4 and 2 epochs. Adapters in particular might prefer a different learning rate. Validation loss was still falling between epochs 1 and 2 in every run, and train and val loss stayed close, so more training would likely have helped.
- **The rank controls are confounded with α.** LoRA α defaulted to 2r, so the r=4 runs also had a smaller effective update. A planned fixed-α rerun (`engram.md`) didn't fit in the budget.
- **"Projector" on Qwen means only `visual.merger`**, not the three DeepStack mergers.
- **One dataset and one backbone**, so the location results can't yet be separated from the domain or the architecture.
- **Top-1 only.** Top-5 was dropped because similar species names inflate it, and there's no confusion-pair analysis yet.

## Where this could go next

- **More fine-grained domains.** Run the same grid on Stanford Cars (loader ready) and Stanford Dogs (stubbed). This tests whether "LoRA ≥ adapter" and the location ranking hold beyond birds.
- **Multiple domains with one backbone.** Run a full method × location grid on each domain to see whether the best location is a property of the model or the task.
- **VLM tasks beyond classification.** Examples are reading text in images (OCR-style VQA), counting, or open-ended description. Those tasks may rely more on the vision encoder or the language model, which could reorder the locations.
- **Tighter experiments.** Run 3+ seeds per cell on one GPU type, tune the learning rate per method, train longer, and use fixed-α rank sweeps (`engram.md`). Other "adapter" variants could be tried too, such as LLaMA-Adapter-style gated prompts, or including the DeepStack mergers in the projector.

## Project layout

```
notebooks/                 exploration and scratch work
  00_baseline_sanity_check.ipynb
  01_lora_scratch.ipynb
  02_adapter_scratch.ipynb
src/llava_peft/            reusable code, importable as `llava_peft`
  utils.py                 .env + HF login, device selection (cuda > mps > cpu)
  data/                    dataset registry; every dataset loads as {image, label}
  model.py                 model/processor loading and generation
  backbones.py             per-backbone settings: model class, image size, method targets + matched sizes per location
  methods/                 PEFT methods: lora.py (peft LoRA), adapter.py (bottleneck adapter, projector tuning)
  eval/metrics.py          scoring predictions against labels
scripts/
  train.py                 fine-tune with a method at a location, save the adapter + train_metrics.json
  evaluate.py              generate on a split, score, save predictions + metrics
reports/                   committed metrics and figures from finished runs
results/                   raw run outputs (gitignored)
RESULTS.md                 full per-run results table
RUNBOOK.md                 step-by-step checklist for running the Qwen grid
TODO.md                    roadmap
```

Load a dataset from anywhere:

```python
from llava_peft.data import get_dataset

spec = get_dataset("birds")
ds = spec.load("test", limit=100)   # columns: image, label
spec.class_names                    # all label strings
spec.prompt                         # question asked to the model
```

To add a domain, create `src/llava_peft/data/<name>.py` with a `DatasetSpec` and register it in `data/__init__.py`. To add a backbone, add an entry to `BACKBONES` in `backbones.py`.

## Setup

From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt   # also installs this repo in editable mode
```

Qwen3-VL needs a recent `transformers` (tested on 5.18) and `torchvision`, because its processor loads a video processor. If an older venv can't import `Qwen3VLForConditionalGeneration`, run `pip install -U transformers peft`. If it's missing torchvision, install it pinned to the torch you already have, so pip doesn't swap out the CUDA build: `pip install torchvision "torch==<your torch version>"`.

Create a `.env` file in the project root with your Hugging Face token:

```
HF_TOKEN=hf_...
```

## Training

```bash
python scripts/train.py --model-id Qwen/Qwen3-VL-2B-Instruct --method adapter --location vision \
    --epochs 2 --run-name qwen_birds_adapter_vision
```

Leave `--rank`, `--bottleneck-size` and `--image-size` unset to get each cell's matched defaults. Add `--limit 50 --val-fraction 0 --epochs 15` for a quick overfit smoke test. Outputs go to `results/<run-name>/`: `adapter/` (the trained weights) and `train_metrics.json` (config, trainable params, train time, peak memory, loss and validation history).

## Running an evaluation

```bash
# zero-shot
python scripts/evaluate.py --model-id Qwen/Qwen3-VL-2B-Instruct --limit 200 --run-name qwen_zeroshot_smoke

# a trained adapter (pass the same --model-id it was trained with)
python scripts/evaluate.py --model-id Qwen/Qwen3-VL-2B-Instruct \
    --adapter-path results/qwen_birds_adapter_vision/adapter --run-name qwen_birds_adapter_vision_eval
```

Outputs go to `results/<run-name>/`: `predictions.jsonl` (one scored row per example) and `metrics.json` (top-1, timing, peak memory). The primary metric is closed-set top-1: each prediction is mapped to its nearest class name.
