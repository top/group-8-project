"""Generate the experiment notebooks."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB_DIR = ROOT / "notebooks"

PIP = (
    "# PyTorch itself is assumed present (JetPack wheel on Jetson / preinstalled on Colab)\n"
    "%pip install -q 'transformers>=4.51' datasets numpy pandas matplotlib\n"
    "import sys, pathlib\n"
    "sys.path.insert(0, str(pathlib.Path.cwd().parent))  # repo root on sys.path"
)


def nb(cells):
    return {
        "cells": [
            {
                "cell_type": t,
                "metadata": {},
                **({"source": s.splitlines(keepends=True)} if t == "markdown"
                   else {"source": s.splitlines(keepends=True), "outputs": [], "execution_count": None}),
            }
            for t, s in cells
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


NB0 = [
    ("markdown",
     "# nb0 — Data protocol\n\n"
     "Materializes the fixed splits (`results/splits.json`) that every run uses:\n"
     "EVAL = official validation (872) · CALIBRATION = 1000 balanced from train ·\n"
     "FT sets 50/200/1000 × seeds {13, 42, 2026} · 4 shots per seed.\n"
     "Also the handbook's \"open the data and look at it\" step."),
    ("code", PIP),
    ("code",
     "from common import data as D\n"
     "ds = D.load_sst2()\n"
     "splits = D.make_splits(ds)\n"
     "print('eval:', len(ds['validation']), '| calibration:', len(splits['calibration']),\n"
     "      '| ft sets:', sorted(splits['ft']), '| shot seeds:', sorted(splits['shots']))"),
    ("code",
     "# look at 20 examples by hand (trial-run step 1)\n"
     "import random\n"
     "r = random.Random(7)\n"
     "for i in r.sample(range(len(ds['validation'])), 20):\n"
     "    ex = ds['validation'][i]\n"
     "    print(f\"[{D.LABEL_WORDS[ex['label']]}] {ex['sentence'][:100]}\")"),
    ("code",
     "# protocol invariants\n"
     "cal = set(splits['calibration'])\n"
     "assert all(not cal & set(v) for v in splits['ft'].values())\n"
     "assert all(not cal & set(v) for v in splits['shots'].values())\n"
     "labels = [ds['train'][i]['label'] for i in splits['calibration']]\n"
     "print('calibration class balance:', sum(labels), '/', len(labels))\n"
     "print('protocol OK')"),
]

NB1 = [
    ("markdown",
     "# nb1 — Encoder path (ModernBERT-base)\n\n"
     "Fine-tunes on each (size, seed) and writes unified prediction CSVs\n"
     "(calibration + eval rows) into `results/`.\n\n"
     "Equivalent CLI: `python scripts/run_encoder.py --size 200 --seed 42`"),
    ("code", PIP),
    ("code",
     "import subprocess\n"
     "from common import data as D\n"
     "for size in D.FT_SIZES:\n"
     "    for seed in D.SEEDS:\n"
     "        subprocess.run([sys.executable, str(D.ROOT / 'scripts' / 'run_encoder.py'),\n"
     "                        '--size', str(size), '--seed', str(seed)], check=True, cwd=D.ROOT)"),
]

NB2 = [
    ("markdown",
     "# nb2 — LLM path (Qwen3-0.6B)\n\n"
     "Prompted only (no training), thinking disabled, label-token probability readout\n"
     "with coverage.\n\n"
     "Equivalent CLI: `python scripts/run_llm.py --shots 4 --seed 42`"),
    ("code", PIP),
    ("code",
     "import subprocess\n"
     "from common import data as D\n"
     "for shots, seed in [(0, None)] + [(4, seed) for seed in D.SEEDS]:\n"
     "    command = [sys.executable, str(D.ROOT / 'scripts' / 'run_llm.py'),\n"
     "               '--shots', str(shots)]\n"
     "    if seed is not None:\n"
     "        command += ['--seed', str(seed)]\n"
     "    subprocess.run(command, check=True, cwd=D.ROOT)"),
]

NB3 = [
    ("markdown",
     "# nb3 — Evaluation\n\n"
     "Loads the main prediction CSVs, computes the main table (mean ± sd over seeds,\n"
     "before/after temperature scaling) and the figures. All metric arithmetic lives\n"
     "in `common/metrics.py`; aggregation in `common/analysis.py`."),
    ("code", PIP),
    ("code",
     "from pathlib import Path\n"
     "import pandas as pd\n"
     "from common import data as D\n"
     "from common.io import load_predictions\n"
     "from common import analysis as A\n"
     "\n"
     "results = D.ROOT / 'results'\n"
     "files = (sorted(results.glob('encoder_ft*_seed*.csv')) +\n"
     "         sorted(results.glob('llm_0shot.csv')) + sorted(results.glob('llm_4shot_seed*.csv')))\n"
     "df = load_predictions(files)\n"
     "print(len(df), 'rows from', len(files), 'files')\n"
     "per_run = A.per_run_metrics(df)\n"
     "table = A.main_table(per_run)\n"
     "pd.set_option('display.width', 160)\n"
     "table"),
    ("code",
     "fig_dir = D.ROOT / 'results' / 'figures'\n"
     "fig_dir.mkdir(exist_ok=True)\n"
     "A.plot_reliability(df, [\n"
     "    ('modernbert-base', 'ft200', 'ModernBERT ft200'),\n"
     "    ('modernbert-base', 'ft1000', 'ModernBERT ft1000'),\n"
     "    ('qwen3-0.6b', '0shot', 'Qwen3-0.6B 0-shot'),\n"
     "    ('qwen3-0.6b', '4shot', 'Qwen3-0.6B 4-shot'),\n"
     "], path=fig_dir / 'reliability.png')"),
    ("code",
     "A.plot_supervision_curves(per_run, path=fig_dir / 'supervision.png')"),
    ("code",
     "# temperature-scaling ablation view\n"
     "cols = ['model', 'setting', 'scaled', 'acc', 'ece', 'brier', 'gap', 'T']\n"
     "table[cols].sort_values(['model', 'setting', 'scaled'])"),
]

NB4 = [
    ("markdown",
     "# nb4 — Base / post-training control\n\n"
     "Run after the main matrix. Both Qwen checkpoints receive identical plain-text\n"
     "completion prompts (no chat template or thinking tokens). 0-shot once and\n"
     "4-shot with the same three example-selection/order seeds. Main CSVs are untouched.\n"
     "Inspect label coverage and top-1 label rates before interpreting calibration;\n"
     "this compares checkpoints, not SFT versus RL separately."),
    ("code", PIP),
    ("code",
     "import subprocess\n"
     "from common import data as D\n"
     "from common.llm import BASE_MODEL_NAME, MODEL_NAME\n"
     "for checkpoint in (BASE_MODEL_NAME, MODEL_NAME):\n"
     "    for shots, seed in [(0, None)] + [(4, seed) for seed in D.SEEDS]:\n"
     "        command = [sys.executable, str(D.ROOT / 'scripts' / 'run_llm.py'),\n"
     "                   '--model', checkpoint, '--prompt-format', 'plain', '--shots', str(shots)]\n"
     "        if seed is not None:\n"
     "            command += ['--seed', str(seed)]\n"
     "        subprocess.run(command, check=True, cwd=D.ROOT)"),
    ("code",
     "subprocess.run([sys.executable, str(D.ROOT / 'scripts' / 'analyze_base.py')],\n"
     "               check=True, cwd=D.ROOT)\n"
     "import json\n"
     "from common.io import load_predictions\n"
     "from common import analysis as A\n"
     "files = sorted((D.ROOT / 'results').glob('llm_*-plain*.csv'))\n"
     "table = A.main_table(A.per_run_metrics(load_predictions(files)))\n"
     "display(table)\n"
     "for path in files:\n"
     "    metadata = json.loads(path.with_suffix('.json').read_text())\n"
     "    print(path.name, {split: {k: v for k, v in values.items() if k != 'top1_token_ids'}\n"
     "                      for split, values in metadata['diagnostics'].items()})"),
]


def main():
    NB_DIR.mkdir(exist_ok=True)
    for name, cells in [("nb0_data_protocol", NB0), ("nb1_encoder", NB1),
                        ("nb2_llm", NB2), ("nb3_eval", NB3), ("nb4_base_control", NB4)]:
        (NB_DIR / f"{name}.ipynb").write_text(json.dumps(nb(cells), indent=1))
        print("wrote", name)


if __name__ == "__main__":
    main()
