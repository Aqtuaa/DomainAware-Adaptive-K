> **VERSI AUDIT TERBARU:** lihat [README_RISET_REVISI.md](README_RISET_REVISI.md) dan [AUDIT_RESEARCH_STATUS.md](AUDIT_RESEARCH_STATUS.md) terlebih dahulu. Bagian lama di bawah merupakan catatan historis dan dapat berisi instruksi yang sudah digantikan.

# Domain-Aware Adaptive-k on WorkBench

The primary experiment is a **single proposed method** with domain prediction followed by thresholded adaptive tool selection. The optional offline ablation explores component contribution; it **does not establish LLM task success**.

## Prerequisites

- Python **3.12+**, VS Code or terminal, dependencies in `requirements.txt`.
- Clone [WorkBench](https://github.com/olly-styles/WorkBench) into `WorkBench/` and check out the commit in `config.json` (`49c7dfd`). This project ZIP does not bundle its source.
- For real LLM runs, configure a valid provider API key in a local `.env` (do **not** upload secrets). See WorkBench's README for its supported providers.
- Check the chosen `agent.model` against WorkBench `MODEL_REGISTRY`. Existing `runs/exp1` was prepared with another model, so **start a NEW run folder** after changing model/algorithm.

## Run locally (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
git clone https://github.com/olly-styles/WorkBench.git WorkBench
git -C WorkBench checkout 49c7dfd
.\.venv\Scripts\python.exe -m pip install -e .\WorkBench
.\.venv\Scripts\python.exe test_logic.py
```

For a dry-run using synthetic tasks and a simulated agent, **not research results**:

```powershell
python run_experiment.py prepare --out runs/smoke_fixed --mock
python run_experiment.py tune --out runs/smoke_fixed --mock
python run_experiment.py validate --out runs/smoke_fixed --mock
python run_experiment.py test --out runs/smoke_fixed --mock
python run_experiment.py report --out runs/smoke_fixed --mock
```

Use a different new run name for every independent experiment. For genuine experiments, omit `--mock`, use a valid provider key, start with `pilot_agent.py`, then run `prepare -> tune -> validate -> test -> report`. Real validation/test calls can incur substantial API cost. Do **not** start `test` until the final method and preregistered decision criteria are settled.

## Research design and safeguards

- `adak/selector.py`: Domain gate uses centroid cosine score with margin `epsilon`. If the selected domains do not contain enough tools to satisfy `min_k`, expand candidate domains in descending domain score order (flag `expanded_domains_for_min_k`). One shared directory tool is always included. Tool selection then uses `tau` and hard bounds `min_k`, `max_k`.
- `adak/split.py`: validation/test separated by `base_template`. **Never tune against held-out test outcomes**.
- `adak/tune.py`: candidates generated from validation score quantiles. Shortlist uses offline domain and write-tool coverage. After real LLM validation, choose the lowest **total API tokens** among configs whose success is within `selection_objective.success_tolerance_pp` percentage points of the best shortlisted config's validation success; ties favor success and latency. The default **2 percentage points is an illustrative research-design choice**. The team must justify and approve this limit **before** running validation or test. This is *not* a noninferiority test against another method.
- `adak/evaluate.py`: cluster bootstrap intervals and failure categories; missing `infra_error` values are not mistaken for errors.
- `adak/agent.py`: real WorkBench executor and state-based outcome scorer. API/network errors are separated from task failures. Agent/tool failures (including no tool calls, empty LLM response, context overflow) count as unsuccessful tasks. Token usage comes from API response, never fabricated.
- `run_experiment.py`: agent latency and retrieval latency are recorded separately; `latency` is their **end-to-end sum**. Preparation manifest, research-code fingerprint, dependency versions, pinned WorkBench commit, model settings and tool catalogue are checked unchanged before tuning, validation, test and report. Aborts instead of silently mixing incompatible runs.
- `ablation_offline.py`: **validation-only** comparison of offline tool definition token ratio and write-tool coverage for component alternatives. No test labels are read or used, and no real agent is run. A task-success claim requires separate agent experiments.
- `test_logic.py`: tests selector invariants, fallback coverage, error classification, ranking objective, latency accounting and manifest change detection. Tests run on mock data only; they are not evidence that real WorkBench/LLM results are correct.
- `check_run.py`: checks available outputs but a zero-error summary is not proof all stages ran.

## Current GitHub artifacts / reproducibility

The existing `runs/exp1` is from **before** these revisions, using `gemini-3-flash` in its manifest while the current `config.json` uses `gemini-2.5-flash`. Old `runs/exp1` files **must not** be used to validate a changed configuration. `runs/mock` is synthetic, not a paper result. Do not mistake missing validation/test for a passed evaluation.

The research should report WorkBench commit/version, embedding model revision, agent model and exact settings, tool text representation, domain fallback semantics, grouping/split, token accounting, API errors and retries, task success and confidence intervals. Any improvement claim needs an appropriate experimental comparator, not only offline coverage or token definition counts.
"# DomainAware-Adaptive-K" 
"# DomainAware-Adaptive-K" 
