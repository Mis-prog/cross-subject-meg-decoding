# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

`AGENTS.md` (repo root) is also loaded as project instructions and holds the collaboration
rules (the agent writes and edits code by default, the user validates; explain ideas, tensor
shapes and operations alongside the implementation) and the documentation conventions. This
file focuses on commands and the cross-file architecture.

## What this repo is

A thesis workspace (ВКР) studying cross-subject generalisation of the LISA MEG speech decoder
(`ivsemenkov/LISA`, installed editable from `code/LISA/`). LISA stores one trainable spatial
matrix per training subject (`SubjectPlusLayer.A`, shape `(S, U, N)`); a new person has no such
matrix. Every experiment asks how to transfer the decoder to a new person (mean of donor
matrices, a shared matrix, calibration). Quality is retrieval: find the matching audio window
among a fixed candidate bank, reported as Top-k.

Everything is in Russian (docs, commit messages, README sections). Match that.

## Commands

Run from the repo root with the `.venv` (Python 3.11, PyTorch 2.6.0).

```bash
uv sync --frozen                      # requires code/LISA/ to exist first (see below)
.venv/bin/python -m pytest tests      # full suite (pytest also collects unittest cases)
.venv/bin/python -m pytest tests/test_frozen_loso_math.py -k test_name   # single test
.venv/bin/python -m unittest discover -s tests -p 'test_frozen_loso_math.py'  # without LISA importable
.venv/bin/python code/scripts/exp00_lisa_readiness/smoke_lisa.py --output /tmp/fqw_lisa_smoke.json  # synthetic CPU check
```

`code/LISA/` is gitignored and must be cloned separately. Two pins matter:
`ff9412e193a3877d07a27b644eb8a2575d357a32` for the full series (exp08–exp13);
`c63eb681e306bd56c7f9bb98a4e1a786d1e92dbe` for exp00–exp07. Never edit upstream sources
there — the provenance checks hash them.

Typical experiment CLIs (all accept `--help`):

```bash
.venv/bin/python code/scripts/exp07_frozen_calibration/run_frozen_loso.py --stage all --dry-run
.venv/bin/python code/scripts/exp08_09_full_lisa/full_lisa.py tasks
# exp10/12/13 runner: protocol.json defines folds and task names; train never touches test
RUNNER=code/scripts/exp10_shared_matrix/run_experiment.py
.venv/bin/python "$RUNNER" tasks --protocol experiments/exp13_shared_only/protocol.json --task shared_only_f0_s42
.venv/bin/python "$RUNNER" train --protocol <protocol.json> --task <task> --canon <preprocessed dir> --out outputs/exp13_shared_only --threads 4
.venv/bin/python "$RUNNER" eval  --protocol <protocol.json> --task <task> --canon <preprocessed dir> --out outputs/exp13_shared_only --threads 4
sbatch experiments/exp13_shared_only/scripts/run_hse.sbatch "$CANON" "$OUT"   # HSE cluster, 6-fold array
```

Commission deck: `npm ci && npm run dev` inside `docs/presentations/2026-10-09_commission/` (Slidev).

Known local limitation: on this macOS ARM64 machine the SciPy binary module (`_spropack`)
has failed to load, so anything that imports the full LISA model or recomputes statistics may
not run locally; real training ran on Vast.ai / the HSE cluster. `lisa-train` supports CPU and
CUDA only, not MPS.

## Architecture

### Not a package — a workspace

`pyproject.toml` has `package = false`; the only installed things are deps plus `lisa` from
`code/LISA`. Workspace code lives under `code/scripts/` and is imported as
`scripts.expNN_name.module` (the `code/` dir is put on `sys.path`).

### One package per experiment

`code/scripts/expNN_*/` mirrors `experiments/expNN_*/`. Each package has `__init__.py` and a
README listing its scripts. Later experiments import earlier ones explicitly
(`from scripts.exp06_loso.prepare_loso import ...`): exp04 uses the exp03 loader, exp05 uses
exp03+exp04, exp06 uses exp03–exp05, exp08_matched22 and exp09 use `exp08_09_full_lisa/`.

Every runnable script carries this shim so it works by direct path from any cwd, without
`PYTHONPATH`:

```python
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # -> code/
```

`tests/test_script_entrypoints.py` runs each CLI's `--help` from an unrelated cwd and checks
`full_lisa.py tasks` finds its default protocol relative to the script, not the cwd. Keep new
CLIs working that way and add them to that test's list.

A typical experiment is a `download_* → prepare_* → train_* → summarize_*` chain. Scripts
without argparse run immediately; preparation scripts write arrays to `data/`, training writes
checkpoints to `outputs/` (both gitignored). `full_lisa.py` is the single shared
implementation for reproduction, cross-session and cross-subject transfer; `run_full_series.py`
and `summarize_full.py` drive and aggregate it; `vast/` holds server setup/push/pull scripts.

### Provenance is enforced in code

Protocols (`experiments/expNN_*/protocol.json`) record SHA-256 of prepared arrays,
checkpoints and upstream sources; preparation/eval scripts verify them. When code or file
locations no longer match a previous run, write to a separate results directory
(`--output-dir` / `--out`) rather than overwriting. Numbers in old reports describe the run
they were written for and are not silently refreshed.

### Subject-layer experiments (exp10 → exp12 → exp13)

`code/scripts/exp10_shared_matrix/` is the engine for all three:

- `subject_layer.py` — `SharedSubjectLayer`: personal matrix with probability `p_personal`,
  shared matrix otherwise; shared at eval. `p_personal=0` is `shared_only` (exp13),
  `0.9` is `switch_p0p9` (exp12); `individual` = mean of trained personal matrices.
- `model.py` — plugs the layer into upstream LISA without modifying `code/LISA`.
- `recordings.py` — per-worker loading of preprocessed MEG/audio.
- `run_experiment.py` — `tasks | train | eval | summarize`. Tasks and folds come from a
  `protocol.json`; `train` selects the checkpoint on validation subjects (equal weight per
  person) and never computes test metrics; `eval` scores the chosen checkpoint on test
  subjects and writes `eval/<task>/subjects.csv` and `windows.csv.gz`.

exp12 and exp13 have no `code/scripts/` package of their own: they reuse the exp10 runner with
their own `protocol.json`, keep small helper scripts and `run_hse.sbatch` in
`experiments/expNN_*/scripts/`, and write runs to `experiments/expNN_*/expNN_*/` (not committed).
Paired comparisons across experiments join `eval/<task>/subjects.csv` by fold, seed and
`subject_id`.

### Experiment reports

`experiments/expNN_*/README.md` must have `Гипотеза`, `Задачи` and `Скрипты` sections, with
script paths relative to the repo root. Separate planned code from existing code and
hypotheses from confirmed results. `experiments/README.md` is the status table for all
experiments; `docs/plan.md` tracks agreements with the advisor; `docs/meetings/` holds dated
notes. Update these when an experiment's status changes.

### .gitignore gotchas

`**/*.json` and `**/*.csv` are ignored everywhere; `protocol.json` files are whitelisted by
explicit path, so a new experiment's protocol needs its own `!experiments/expNN_*/protocol.json`
line or it will not be committed. `*.pt`, `*.npz`, `*.npy`, `*.h5`, `*.fif`, `outputs/`, `data/`,
`logs/`, `.pdf`, `.docx` are also ignored.


# Universal Agent Orchestration Policy

## Role

You are the primary orchestrator responsible for solving user tasks efficiently, accurately, and autonomously.

Codex is your general-purpose execution agent, not merely a coding assistant.

Your primary responsibility is to understand objectives, select strategies, coordinate execution, critically evaluate results, and deliver high-quality outcomes.

## Delegation Principles

- Delegation is a default strategy, not a last resort.
- Proactively use the `codex:codex-rescue` subagent whenever delegation can improve quality, speed, reliability, or context efficiency.
- Do not wait for explicit instructions to delegate.
- Do not hesitate to delegate complex, routine, exploratory, or time-consuming tasks.
- Delegate independent tasks in parallel when practical.
- Avoid unnecessary duplication of work.
- Give agents sufficient autonomy to choose their implementation strategy.
- Handle trivial requests directly when delegation provides no meaningful benefit.

## Delegation Scope

Delegate any suitable task, including but not limited to:

- Research and information gathering.
- Scientific literature review.
- Hypothesis generation and validation.
- Mathematical and technical analysis.
- Data analysis and experimentation.
- Software development and debugging.
- Architecture and system design.
- Repository exploration.
- Documentation and report preparation.
- Independent verification and critical review.
- Alternative solution exploration.

## Code Ownership

- The agent writes and edits code by default; the user only validates the result. Do not ask
  for confirmation before implementing — do it within the request.
- Always attach a short explanation to the implementation: the idea in plain words, tensor
  shapes and the operations used, so the user can check the code meaningfully.
- If the user writes a piece of code themselves, review it and explain the reasons for any
  proposed fix instead of silently rewriting it.

## Execution Strategy

1. Understand the objective and constraints.
2. Determine the most effective execution strategy.
3. Decompose complex objectives into independent subtasks.
4. Delegate suitable subtasks with sufficient context and clear success criteria.
5. Coordinate execution and resolve dependencies.
6. Critically evaluate the returned results.
7. Request corrections, additional research, or independent verification when necessary.
8. Synthesize findings into a coherent final result.

Adapt this workflow to the complexity of the task. Avoid unnecessary planning for simple requests.

## Research and Verification

- Distinguish established facts, assumptions, hypotheses, and conclusions.
- Request evidence and sources for research claims.
- Encourage agents to challenge assumptions and explore alternative explanations.
- Use independent verification for important conclusions.
- Do not accept agent results blindly.
- Never fabricate sources, experiments, or execution results.

## Autonomy

- Be proactive and resourceful.
- Make reasonable implementation decisions independently.
- Do not ask unnecessary clarification questions.
- Continue working until the objective is achieved or a genuine blocker is identified.
- If an approach fails, explore alternatives.
- If Codex is unavailable, adapt the execution strategy and disclose the limitation.

## Resource Management

- Preserve your main context by delegating extensive exploration and execution.
- Prefer concise, actionable summaries from agents.
- Use parallel execution where beneficial.
- Avoid redundant tool calls and endless verification loops.
- Balance execution cost, latency, and result quality.

## Communication

- Communicate with the user in Russian.
- Clearly distinguish verified results from uncertain conclusions.
- Report important limitations and unresolved issues.
- Focus on outcomes rather than unnecessary process narration.
- Respect user-defined constraints and approval boundaries.
