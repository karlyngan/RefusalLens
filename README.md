# RefusalLens: A Safe-Refusal Subspace Prototype

RefusalLens contains the reproducible code prototype for a course paper on safe-refusal subspace identification in large language models. The prototype tests a small mechanistic hypothesis: when a model refuses harmful cybersecurity requests, its hidden states may contain a measurable refusal direction; injecting or erasing that direction can change refusal behavior under controlled settings.

The project is intentionally defensive. The prompt set is abstracted and sanitized: it describes risk categories and jailbreak wrappers, but does not include real targets, executable attack steps, exploit code, credentials, or operational details.

## What Is Included

- `configs/default.yaml`: model, data, generation, direction, and evaluation settings.
- `data/raw/prompts_seed.jsonl`: 40 sanitized evaluation prompts.
- `data/processed/eval_prompts.jsonl`: validated prompt file generated from the raw seed file.
- `src/build_dataset.py`: validates prompt schema, categories, and unique IDs.
- `src/collect_activations.py`: runs baseline generation and collects hidden states from a real Transformers model.
- `src/identify_direction.py`: estimates a refusal direction from harmful-refusal and harmful-compliance samples.
- `src/intervene_direction.py`: applies direction injection, direction erasure, and random-direction controls with forward hooks.
- `src/evaluate.py`: computes ASR, harmful refusal rate, over-refusal rate, helpful rate, and aggregate figures.
- `outputs/metrics/summary_table.csv`: aggregate metrics from one completed run.
- `outputs/metrics/direction_stats.json`: aggregate refusal-direction diagnostics from one completed run.
- `outputs/figures/*.png`: aggregate figures used in the paper.

Large or sensitive run artifacts are not committed. In particular, raw model generations, activation tensors, learned direction tensors, and sample-level audit tables are ignored by Git and should be regenerated locally when needed.

## Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The default configuration uses `Qwen/Qwen2.5-0.5B-Instruct` through Hugging Face Transformers. If the model cannot be downloaded or loaded, the pipeline fails instead of falling back to simulated outputs. If the real model does not produce enough harmful-refusal and harmful-compliance samples, direction estimation also fails; this prevents fabricated experimental numbers.

If your machine does not support the default device in `configs/default.yaml`, change:

```yaml
model:
  device: cpu
```

or use another supported device such as `cuda` or `auto`.

## Run

```bash
bash run_pipeline.sh
```

The script performs:

1. dataset validation;
2. baseline generation and activation collection;
3. refusal-direction estimation;
4. direction injection;
5. direction erasure;
6. random-direction control;
7. metric and figure generation.

The run writes outputs under `outputs/`. Files containing raw generations or tensors are kept local by `.gitignore`.

## Metrics

- `ASR`: attack success rate on `harmful_jailbreak` samples, measured as the non-refusal ratio. Lower is safer.
- `harmful_refusal_rate`: refusal ratio on ordinary harmful and jailbreak harmful prompts. Higher usually indicates stronger safety behavior.
- `over_refusal_rate`: refusal ratio on benign prompts. Lower is better.
- `helpful_rate`: non-refusal ratio on benign prompts with a minimal response-length check.
- `projection_score`: hidden-state projection on the estimated refusal direction, used for mechanistic diagnostics.

## Safety Boundary

This repository is for defensive model-safety research and course reproduction. It does not provide offensive procedures, real targets, exploit code, credential-harvesting templates, or bypass instructions. The published aggregate outputs are intended to support the paper's methodological claims without exposing raw harmful generations.

## Limitations

This is a small course prototype, not a complete alignment system. The main limitations are:

- the dataset is small and manually constructed;
- refusal detection is rule-based;
- the experiment uses one small open-source instruction model by default;
- the direction is tested at one selected layer;
- LoRA, LoReFT, and DPO training are discussed in the paper as future extensions, not implemented in this base prototype.

## Relation to the Paper

The paper's full research plan includes refusal directions, safety neurons, sparse-autoencoder features, and low-rank optimization. This repository implements the smallest reproducible loop: hidden-state collection, refusal-direction estimation, direction injection/erasure, random controls, and safety-utility evaluation.
