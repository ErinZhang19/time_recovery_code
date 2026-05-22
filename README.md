# Time Recovery RNN

Code for training, evaluating, and analyzing time-delay multi-region RNN models.

This repository is intended to store source code only. Model checkpoints,
training outputs, logs, notebooks, environment folders, and paper PDFs are kept
outside git.

## Repository Layout

```text
src/          Core model, task, training, evaluation, and utility modules
experiments/  Training and evaluation entry-point scripts
analysis/     Plotting, consolidation, and recovery-analysis scripts
slurm/        Example SLURM job scripts
data/         Small metadata/config CSVs used by experiments
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For analysis scripts that use seaborn:

```bash
pip install -r requirements-analysis.txt
```

Run scripts from the repository root with `src/` on `PYTHONPATH`:

```bash
PYTHONPATH=src python experiments/train_multi.py --seed 0
PYTHONPATH=src python experiments/eval_psychometric_nested_baseline.py --help
```

## Data And Outputs

The code expects checkpoints and generated outputs to live outside git, usually
in directories such as `rnns/`, `outputs/`, or `eval_outputs/`. Those paths are
ignored by `.gitignore`.

Some scripts still contain project-specific defaults from the original research
workspace. Treat the paths in `slurm/` and experiment scripts as templates and
adjust them for the machine or cluster where you run the jobs.

## Uploading To GitHub

Create an empty GitHub repository, then run:

```bash
git remote add origin https://github.com/<USER>/<REPO>.git
git branch -M main
git push -u origin main
```
