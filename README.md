# Are Small Autoregressive Language Models More Overconfident than Encoder Classifiers on Short-Text Decisions?

MIA 5150 course project (Group 8): a controlled calibration study comparing ModernBERT-base (fine-tuned encoder) against Qwen3-0.6B (prompted LLM) on SST-2.

**Team:** Ray Tang (ztang032@uottawa.ca), Chijioke James Anumba (canum055@uottawa.ca)

## Layout

```
common/          shared modules: data splits, metrics (ECE/Brier), prediction-file IO
notebooks/       nb0 data protocol · nb1 encoder · nb2 LLM · nb3 evaluation & plots
results/         prediction CSVs and analysis tables
docs/            experiment protocol and record
```

## Prediction file format

Every run (any model, any setting) writes one CSV to `results/`:

```
idx, split, true_label, p_positive, p_negative, logit_positive, logit_negative, coverage, latency_ms, model, setting, seed
```

`coverage` = P(positive)+P(negative) before normalization (LLM only; empty for encoders).

## Reproducing

1. Run `notebooks/nb0_data_protocol.ipynb` once to materialize the fixed splits.
2. `nb1` (encoder) and `nb2` (LLM) call the same scripts as the command line and produce prediction CSVs into `results/`. Re-running overwrites those files.
3. `nb3` computes the main table (accuracy, ECE, Brier, latency) and reliability diagrams from the CSVs, including the temperature-scaling ablation.

Dependencies are installed at the top of each notebook; PyTorch is assumed present. The LLM script resolves the current model revision through Hugging Face before loading it, so reproduction requires network access. The original main-run revisions were not recorded. Notebook kernel execution and Colab portability have not been verified.

## Hardware

Experiments and all latency numbers: NVIDIA Jetson Orin AGX (64 GB unified memory).

## Optional Base control

After the main matrix, run `notebooks/nb4_base_control.ipynb` or `bash scripts/run_base_control.sh`. This compares `Qwen/Qwen3-0.6B-Base` and `Qwen/Qwen3-0.6B` on identical plain-completion prompts, at 0-shot and 4-shot (three seeds). Results have a `-plain` suffix and do not overwrite the main chat runs. Companion JSON files record model revision, prompt, shot indices, top-1 label rate, and coverage diagnostics. Read the control limitations in [the protocol](docs/protocol.md) before attributing differences to post-training.

`python scripts/analyze_base.py` verifies all eight runs are paired and complete, then writes control-only tables, coverage/class diagnostics, paired differences, and a reliability plot to `results/base_control/`. These do not alter the original main-experiment tables.
