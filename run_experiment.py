#!/usr/bin/env python3
"""Domain-Aware Adaptive-k on WorkBench.

Stages (run in order; every stage writes to --out):
  prepare   load data, build tool embeddings, template-level split
  tune      offline grid on VALIDATION tasks -> shortlist
  validate  run agent on shortlist (validation tasks) -> freeze best config
  test      run frozen config once on held-out tasks (refuses without frozen_config.json)
  report    CIs, H1-H3, failure coding
Add --mock for a synthetic dry run (no network, no LLM; outputs are NOT results).
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
import numpy as np, pandas as pd
from adak import data as D
from adak.encoders import make_encoder
from adak.selector import DomainAwareAdaptiveK, Params
from adak.split import template_split, apply_split
from adak import tune as T
from adak.agent import MockAgent, is_quota_or_rate_limit_error
from adak.tune import task_row
from adak.evaluate import analyse, build_failure_analysis, compute_test_metrics


def apply_frozen_tool_definition_tokens(tools, frozen_tool_records):
    """Restore manifest-frozen definition token counts after validating tool text.

    This keeps resumed runs' token ratios stable if the local tiktoken cache is
    unavailable (the provider usage remains measured independently by the API).
    """
    records = {str(r["id"]): r for r in frozen_tool_records}
    current = {t.id: t for t in tools}
    if set(records) != set(current):
        raise RuntimeError("Frozen manifest tool IDs do not match the loaded tool catalogue.")
    import hashlib
    for tool_id, tool in current.items():
        expected_hash = records[tool_id].get("text_sha256")
        actual_hash = hashlib.sha256(tool.text.encode()).hexdigest()
        if expected_hash != actual_hash:
            raise RuntimeError(f"Frozen manifest text hash differs for tool {tool_id}; refusing continuation.")
        tool.def_tokens = int(records[tool_id]["def_tokens"])
    return tools


def free_tier_gate_error(
    model: str,
    api_key: str | None,
    free_tier_confirmed: str | None,
    paid_billing_confirmed: str | None = None,
) -> str | None:
    """Require an explicit billing-mode confirmation before continuation API calls."""
    if model != "gemini-3.5-flash":
        return "The free-tier continuation is frozen to gemini-3.5-flash."
    if not api_key:
        return "GEMINI_API_KEY is missing."
    if paid_billing_confirmed == "1":
        return None
    if free_tier_confirmed != "1":
        return ("Confirm the intended billing mode: set ADAK_GEMINI_FREE_TIER_CONFIRMED=1 for a no-billing "
                "Free Tier project, or ADAK_GEMINI_PAID_BILLING_CONFIRMED=1 for a billing-enabled project.")
    return None


def require_free_tier_for_continuation(cfg, out_dir):
    """Require an explicit Free Tier attestation before running continuation tasks."""
    if not os.path.isfile(os.path.join(out_dir, "continuation_metadata.json")):
        return
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(cfg["workbench_repo"], ".env"))
        load_dotenv()
    except Exception:
        pass
    problem = free_tier_gate_error(
        cfg.get("agent", {}).get("model", ""),
        os.environ.get("GEMINI_API_KEY"),
        os.environ.get("ADAK_GEMINI_FREE_TIER_CONFIRMED"),
        os.environ.get("ADAK_GEMINI_PAID_BILLING_CONFIRMED"),
    )
    if problem:
        sys.exit("[NO-COST GUARD] " + problem + " No API request was sent.")


def load(cfg, mock, frozen_tool_records=None):
    if mock:
        tools, tasks = D.mock_tools(cfg["tool_text"]["split_name"]), D.mock_tasks(cfg["seed"])
    else:
        tools = D.load_workbench_tools(cfg["workbench_repo"], cfg["tool_text"]["split_name"])
        tasks = D.load_workbench_tasks(cfg["workbench_repo"])
        if frozen_tool_records is not None:
            tools = apply_frozen_tool_definition_tokens(tools, frozen_tool_records)
    enc = make_encoder(cfg["encoder"], mock)
    return tools, tasks, enc, DomainAwareAdaptiveK(tools, enc)


def make_agent(cfg, mock, tools):
    if mock: return MockAgent(cfg["seed"])
    from adak.agent import RealAgent
    return RealAgent(cfg["agent"], {t.id: t for t in tools}, cfg["workbench_repo"])


def jdump(o, p): json.dump(o, open(p, "w"), indent=2, default=str)


def _load_ckpt(path, config_id):
    done = {}
    if path and os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            if not line.strip(): continue
            r = json.loads(line)
            saved_errors = " ".join(str(r.get(k) or "") for k in ("infra_error", "agent_error"))
            # Retry both newly classified provider errors and legacy checkpoint
            # rows where Gemini HTTP 402 was incorrectly stored as agent_error.
            if (r.get("config_id") == config_id and not r.get("infra_error")
                    and not is_quota_or_rate_limit_error(saved_errors)):
                done[r["task_idx"]] = r
    return done


def run_tasks(selector, agent, tasks, params: Params, tools_by_id, config_id=None, ckpt=None, max_infra=5):
    """Runs tasks sequentially (WorkBench sandbox state is global). Appends every finished task to `ckpt`
    (jsonl) so an interrupted run can resume without repeating finished tasks or their cost."""
    done = _load_ckpt(ckpt, config_id)
    if done: print(f"[resume] {config_id}: {len(done)}/{len(tasks)} tasks already in checkpoint")
    rows = []
    consec = 0
    for n, t in enumerate(tasks, 1):
        if t.idx in done:
            rows.append(done[t.idx]); continue
        r0 = time.perf_counter()
        a, s = selector.score([t.query]); sel = selector.select(a[0], s[0], params)
        dscores = {d: round(float(x), 5) for d, x in zip(selector.domains, a[0])}
        tscores = {tl.id: round(float(x), 5) for tl, x in zip(selector.cand, s[0])}
        retr = time.perf_counter() - r0
        rec = agent.run(t, sel.tool_ids)
        row = task_row(selector, t, sel)
        miss_in_dom = [w for w in t.write_tools if w not in sel.tool_ids and tools_by_id[w].domain in sel.domains]
        row = {"config_id": config_id, "task_idx": t.idx, "query": t.query, "base_template": t.base_template,
               "n_domains": t.n_domains, "true_domains": t.domains, "pred_domains": sel.domains,
               "write_tools": t.write_tools, "selected_tools": sel.tool_ids, "flags": sel.flags,
               "domain_scores": dscores, "tool_scores": tscores,
               "write_tool_omitted_in_selected_domain": bool(miss_in_dom),
               "token_ratio": row["def_tokens"] / selector.full_catalogue_tokens,
               "retrieval_latency": retr, **row, **{k: v for k, v in vars(rec).items()},
               "agent_latency": rec.latency, "latency": retr + rec.latency}
        rows.append(row)
        if ckpt:
            with open(ckpt, "a", encoding="utf-8") as f: f.write(json.dumps(row, default=str) + "\n")
        if is_quota_or_rate_limit_error(row.get("infra_error")):
            sys.exit(f"\n[STOP] API quota/rate limit terdeteksi ({str(row['infra_error'])[:120]}).\n"
                     f"Progres tersimpan di {ckpt}. Tidak ada retry otomatis; cek bahwa project tetap Free Tier, "
                     "lalu jalankan ulang untuk melanjutkan setelah kuota tersedia.")
        consec = consec + 1 if row.get("infra_error") else 0
        if max_infra and consec >= max_infra:
            sys.exit(f"\n[STOP] {consec} task berturut-turut gagal karena error API/kuota (contoh: {str(row['infra_error'])[:90]}).\n"
                     f"Progres tersimpan di {ckpt}. Tunggu kuota pulih / cek billing, lalu jalankan perintah yang SAMA untuk melanjutkan.")
        if n % 10 == 0: print(f"  {config_id}: {n}/{len(tasks)} tasks")
    return rows


def validate_full_coverage(rows, tasks, *, mock: bool, stage: str):
    """Stop before freezing/reporting if a task failed due to infrastructure.

    Agent failures are legitimate unsuccessful task outcomes. API/infra failures
    are NOT research outcomes and must be retried using the checkpoint.
    """
    by_id = {t.idx for t in tasks}
    ids = [r.get("task_idx") for r in rows]
    if len(rows) != len(tasks) or len(ids) != len(set(ids)) or set(ids) != by_id:
        raise RuntimeError(f"{stage}: missing, duplicate, or unexpected task records")
    incomplete = [r for r in rows if r.get("infra_error") is not None
                  and pd.notna(r.get("infra_error")) and str(r.get("infra_error")).strip()]
    if incomplete:
        raise RuntimeError(f"{stage}: {len(incomplete)} infrastructure errors remain; rerun using same checkpoint")
    for r in rows:
        if not mock:
            tok, calls = r.get("total_tokens"), r.get("llm_calls")
            if (tok is None or pd.isna(tok) or not np.isfinite(float(tok)) or float(tok) <= 0
                    or calls is None or pd.isna(calls) or float(calls) < 1):
                raise RuntimeError(f"{stage}: no verifiable API usage for task {r['task_idx']}")
        if any(r.get(k) is None or not np.isfinite(float(r[k])) or r[k] < 0
               for k in ("latency", "retrieval_latency", "agent_latency")):
            raise RuntimeError(f"{stage}: invalid latency for task {r['task_idx']}")


def implementation_hash() -> str:
    """Fingerprint executable research code, not README/results.

    Catches silent algorithm edits between prepare, validation and final test.
    """
    from pathlib import Path
    root = Path(__file__).resolve().parent
    paths = [root / "run_experiment.py", *(root / "adak").glob("*.py")]
    h = hashlib.sha256()
    for file in sorted(paths):
        h.update(file.relative_to(root).as_posix().encode())
        h.update(file.read_bytes())
    return h.hexdigest()


def write_manifest(cfg, tools, tasks, enc, mock, path):
    """Catatan reproduksibilitas (Bagian 3.3 proposal): commit sebenarnya, versi paket, encoder, hash teks tool."""
    import platform, subprocess, importlib.metadata as md
    def ver(m):
        try: return md.version(m)
        except Exception: return None
    commit = None
    if not mock:
        try: commit = subprocess.check_output(["git", "-C", cfg["workbench_repo"], "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception: commit = "unknown"
        cfgc = str(cfg.get("workbench_commit", ""))
        if commit != "unknown" and not commit.startswith(cfgc):
            print(f"WARNING: workbench_commit di config.json ({cfgc}) BEDA dari commit sebenarnya ({commit[:7]}). Perbarui config.json.")
    man = {"created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "mock": mock,
           "implementation_sha256": implementation_hash(),
           "workbench_commit_actual": commit, "workbench_commit_in_config": cfg.get("workbench_commit"),
           "python": platform.python_version(), "platform": platform.platform(),
           "packages": {m: ver(m) for m in ["numpy", "pandas", "scipy", "sentence-transformers", "torch", "transformers", "tiktoken", "openai", "tenacity"]},
           "encoder": enc.name, "encoder_cfg": cfg["encoder"], "tool_text_split_name": cfg["tool_text"]["split_name"],
           "token_counting": "tiktoken cl100k_base on WorkBench render_tool_description (definition tokens); API `usage` for run tokens",
           "n_tools": len(tools), "n_tasks": len(tasks), "agent_cfg": cfg.get("agent"),
           "tools": [{"id": t.id, "domain": t.domain, "def_tokens": t.def_tokens, "text_sha256": hashlib.sha256(t.text.encode()).hexdigest()} for t in tools],
           "config": cfg}
    json.dump(man, open(path, "w"), indent=2, default=str)


def _commit_sha(repo: str) -> str:
    import subprocess
    try:
        return subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def assert_run_unchanged(out_dir: str, cfg: dict, mock: bool, tools) -> str:
    """Fail closed on changes to config, WorkBench commit, or tool catalogue."""
    path = os.path.join(out_dir, "manifest.json")
    if not os.path.isfile(path):
        sys.exit(f"Missing {path}. Run prepare in a NEW output directory first.")
    man = json.load(open(path))
    if man.get("mock") != mock:
        sys.exit("Mock/real mode differs from prepare. Use a new --out directory.")
    if man.get("implementation_sha256") != implementation_hash():
        sys.exit("Research implementation changed since prepare. Start a NEW experiment run.")
    old_cfg = man.get("config")
    if old_cfg != cfg:
        sys.exit("config.json changed since prepare. Start a NEW --out folder and redo prepare/tune; "
                 "do not reuse this validation/test split with a different model or parameters.")
    old_tools = [(t["id"], t["text_sha256"], t["def_tokens"]) for t in man.get("tools", [])]
    now_tools = [(t.id, hashlib.sha256(t.text.encode()).hexdigest(), t.def_tokens) for t in tools]
    if old_tools != now_tools:
        sys.exit("Tool catalogue changed since prepare. Start a NEW experiment folder.")
    import importlib.metadata as md
    for package, old_version in man.get("packages", {}).items():
        try:
            new_version = md.version(package)
        except md.PackageNotFoundError:
            new_version = None
        if old_version != new_version:
            sys.exit(f"Package {package} changed: {old_version} -> {new_version}. Start a new run.")
    if not mock:
        actual = _commit_sha(cfg["workbench_repo"])
        if actual == "unknown" or not actual.startswith(str(cfg.get("workbench_commit", ""))):
            sys.exit("WorkBench git commit is missing or differs from pinned config. Restore the pinned commit.")
        if man.get("workbench_commit_actual") != actual:
            sys.exit("WorkBench commit changed since prepare. Start a NEW experiment folder.")
    return config_hash(cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "tune", "validate", "test", "report"])
    ap.add_argument("--config", default="config.json"); ap.add_argument("--out", default="runs/exp1")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    cfg = json.load(open(a.config)); os.makedirs(a.out, exist_ok=True)
    P = lambda f: os.path.join(a.out, f)
    frozen_tool_records = None
    if a.stage != "prepare" and os.path.isfile(P("manifest.json")):
        frozen_tool_records = json.load(open(P("manifest.json"), encoding="utf-8")).get("tools")
    tools, tasks, enc, selector = load(cfg, a.mock, frozen_tool_records)
    tools_by_id = {t.id: t for t in tools}
    if not a.mock:
        if len(tools) != 27 or len(selector.cand) != 26 or len(selector.shared) != 1 or len(selector.domains) != 5:
            sys.exit("Unexpected WorkBench catalogue: expected 26 domain tools, 1 shared tool, 5 domains")
        if len({t.id for t in tools}) != len(tools):
            sys.exit("Duplicate tool identifiers detected")
        if len(tasks) != 690 or len({t.base_template for t in tasks}) != 69:
            sys.exit("Unexpected WorkBench data: expected 690 tasks from 69 base templates")
        if any(not t.query.strip() or not t.domains or any(d not in selector.domains for d in t.domains)
               for t in tasks):
            sys.exit("Invalid task query or unknown/missing domain label")
        actual = _commit_sha(cfg["workbench_repo"])
        if actual == "unknown" or not actual.startswith(str(cfg.get("workbench_commit", ""))):
            sys.exit("WorkBench source is missing or not at the pinned commit")
        import subprocess
        dirty = subprocess.run(["git", "-C", cfg["workbench_repo"], "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True)
        if dirty.stdout.strip():
            sys.exit("WorkBench tracked files modified locally; restore a clean pinned checkout")
        try:
            import tiktoken
        except ImportError:
            sys.exit("tiktoken is required for real research runs; install requirements first")
        unknown = sorted({w for t in tasks for w in t.write_tools if w not in tools_by_id})
        if unknown: sys.exit(f"Write tools in task outcomes not found in catalogue: {unknown}\nCatalogue ids: {sorted(tools_by_id)}")
        from collections import Counter
        print("tasks:", len(tasks), "| templates:", len({t.base_template for t in tasks}),
              "| #domains:", dict(sorted(Counter(t.n_domains for t in tasks).items())),
              "| with >=1 write tool:", sum(bool(t.write_tools) for t in tasks))
    if a.mock: print("*** MOCK MODE: synthetic data, hashing encoder, simulated agent. Not experimental results. ***")
    signature = assert_run_unchanged(a.out, cfg, a.mock, tools) if a.stage != "prepare" else config_hash(cfg)

    if a.stage == "prepare":
        if os.path.exists(P("manifest.json")) or os.path.exists(P("split.json")):
            sys.exit("Output directory already prepared; use a NEW --out directory to avoid overwriting prior results")
        sp = template_split(tasks, cfg["split"]["n_validation_templates"], cfg["seed"])
        val, test = apply_split(tasks, sp)
        sp.update({"n_val_tasks": len(val), "n_test_tasks": len(test), "encoder": enc.name,
                   "workbench_commit": cfg["workbench_commit"], "n_tools": len(tools),
                   "full_catalogue_tokens": selector.full_catalogue_tokens, "mock": a.mock})
        jdump(sp, P("split.json")); write_manifest(cfg, tools, tasks, enc, a.mock, P("manifest.json"))
        print(f"validation: {len(val)} tasks / {len(sp['validation_templates'])} templates; test: {len(test)} / {len(sp['test_templates'])}")

    elif a.stage == "tune":
        val, _ = apply_split(tasks, json.load(open(P("split.json"))))
        A, S = selector.score([t.query for t in val])
        grid, meta = T.build_grid(selector, A, S, cfg["grid"])
        df = T.run_grid(selector, val, A, S, grid)
        df.to_csv(P("grid_offline_validation.csv"), index=False)
        sl = T.shortlist(df, cfg["shortlist_size"], cfg.get("shortlist_tol", 0.10)).reset_index(drop=True); sl["config_id"] = [f"c{i}" for i in range(len(sl))]
        sl.to_csv(P("shortlist.csv"), index=False); jdump(meta, P("grid_meta.json"))
        print(f"{len(grid)} configs evaluated; shortlist:\n{sl.round(3).to_string()}")
        for w in T.edge_warnings(sl, meta, cfg["grid"]): print("WARNING:", w)

    elif a.stage == "validate":
        val, _ = apply_split(tasks, json.load(open(P("split.json"))))
        sl = pd.read_csv(P("shortlist.csv")); agent = make_agent(cfg, a.mock, tools); rows = []
        for _, c in sl.iterrows():
            p = Params(float(c.epsilon), float(c.tau), int(c.min_k), int(c.max_k))
            rows += run_tasks(selector, agent, val, p, tools_by_id, c.config_id, ckpt=P("validation_ckpt.jsonl"), max_infra=cfg.get("max_consecutive_infra", 5))
        vr = pd.DataFrame(rows); vr.to_json(P("validation_agent_runs.jsonl"), orient="records", lines=True)
        for config_id, group in vr.groupby("config_id"):
            validate_full_coverage(group.to_dict(orient="records"), val, mock=a.mock,
                                   stage=f"validation {config_id}")
        bad_tasks = set(vr[vr.infra_error.notna()].task_idx)
        if bad_tasks:
            sys.exit(f"{len(bad_tasks)} validation tasks still have infrastructure errors. "
                     "Fix the API/network and re-run validate to retry from checkpoint before freezing.")
        expected_configs = set(sl.config_id)
        for idx, group in vr.groupby("task_idx"):
            if set(group.config_id) != expected_configs:
                sys.exit(f"Task {idx} was not run with every config; refusing incomparable validation ranking")
        ok = vr
        ranking = T.choose_final(ok, cfg["selection_objective"]["success_tolerance_pp"]); ranking.to_csv(P("validation_ranking.csv"), index=False)
        best = sl[sl.config_id == ranking.iloc[0].config_id].iloc[0]
        frozen = {"params": Params(float(best.epsilon), float(best.tau), int(best.min_k), int(best.max_k)).asdict(),
                  "config_id": best.config_id, "validation_success": float(ranking.iloc[0].success),
                  "encoder": enc.name, "agent": cfg["agent"]["model"], "agent_cfg": cfg["agent"],
                  "config_hash": signature, "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "mock": a.mock}
        frozen["sha256"] = hashlib.sha256(json.dumps(frozen["params"], sort_keys=True).encode()).hexdigest()
        jdump(frozen, P("frozen_config.json")); print(ranking.round(3).to_string()); print("FROZEN:", frozen["params"])

    elif a.stage == "test":
        if not os.path.exists(P("frozen_config.json")): sys.exit("Refusing: no frozen_config.json (run `validate` first).")
        if os.path.exists(P("test_logs.jsonl")): sys.exit("Refusing: test already run. Test set is evaluated once; delete manually only for a documented repeat.")
        fz = json.load(open(P("frozen_config.json")))
        if fz.get("config_hash") != signature or fz.get("mock") != a.mock:
            sys.exit("Frozen configuration is missing a matching config hash. "
                     "Do NOT test with a modified model/encoder/config; make a new run instead.")
        require_free_tier_for_continuation(cfg, a.out)
        p = Params(**fz["params"])
        write_manifest(cfg, tools, tasks, enc, a.mock, P("manifest_test.json"))
        _, test = apply_split(tasks, json.load(open(P("split.json"))))
        rows = run_tasks(selector, make_agent(cfg, a.mock, tools), test, p, tools_by_id, fz["config_id"], ckpt=P("test_ckpt.jsonl"), max_infra=cfg.get("max_consecutive_infra", 5))
        validate_full_coverage(rows, test, mock=a.mock, stage="held-out test")
        pd.DataFrame(rows).to_json(P("test_logs.jsonl"), orient="records", lines=True)
        print(f"{len(rows)} test tasks logged")

    elif a.stage == "report":
        if not os.path.exists(P("frozen_config.json")):
            sys.exit("Missing frozen configuration; cannot produce a research report")
        if json.load(open(P("frozen_config.json"))).get("config_hash") != signature:
            sys.exit("Frozen configuration changed since experiment; refusing report")
        if not os.path.exists(P("manifest_test.json")):
            sys.exit("Missing test manifest. Run test with frozen config before reporting.")
        if json.load(open(P("manifest_test.json"))).get("config") != cfg:
            sys.exit("Report config differs from actual test config; use the original experiment config.")
        logs = pd.read_json(P("test_logs.jsonl"), lines=True)
        _, test = apply_split(tasks, json.load(open(P("split.json"))))
        validate_full_coverage(logs.to_dict(orient="records"), test, mock=a.mock, stage="report")
        text, df = analyse(logs, cfg["bootstrap"]["B"])
        metrics_summary = compute_test_metrics(logs, B=cfg["bootstrap"]["B"])
        _, _, failed_df = build_failure_analysis(logs)
        metadata = (f"> Run: {a.out} | WorkBench: {cfg['workbench_commit']} "
                    f"| Encoder: {cfg['encoder']['model']} "
                    f"| LLM: {cfg['agent']['model']} | Full dataset: {len(tasks)} tasks\n\n"
                    "> This is a single-method evaluation, not proof of improvement over a baseline. "
                    "Tool-definition tokens are an estimate based on cl100k_base, "
                    "while per-task token usage comes from provider API usage.\n\n")
        text = metadata + text
        if a.mock: text = "> **MOCK RUN – simulated agent, synthetic data. Do not report.**\n\n" + text
        with open(P("report.md"), "w", encoding="utf-8") as f:
            f.write(text)
        df.to_csv(P("test_task_level.csv"), index=False)
        failed_df.to_csv(P("test_failed_tasks.csv"), index=False)
        jdump(metrics_summary, P("test_metrics_summary.json"))
        print(text)


if __name__ == "__main__":
    main()
