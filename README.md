# knowledge-boundary-direction

Mechanistic study of the linear representation of epistemic status in open-weight LLMs, across model families and knowledge domains.

## Setup

From an existing Python 3.10 environment with PyTorch and HuggingFace transformers installed:

```
pip install -r requirements.txt
pip install -e .
```

## Layout

```
src/kbd/        core library
configs/        YAML configs for models, domains, experiments
notebooks/      compute-heavy phases (run on Colab) and inspection
scripts/        CLI entry points for batch jobs
data/           generated datasets (raw inputs gitignored)
results/        experiment outputs (gitignored)
tests/          unit tests for data and probe code
paper/          manuscript and figures
```

## Configuration

All experiment knobs live in `configs/`:

- `models.yaml` lists the models in scope and their HuggingFace identifiers
- `domains.yaml` specifies dataset construction targets and balancing rules
- `experiment.yaml` holds run-specific hyperparameters (filled per experiment)

Paths can be overridden by setting `KBD_ROOT`, `KBD_DATA`, `KBD_RESULTS` in the environment.
