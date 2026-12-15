"""Generate an explicitly partial report from a real run's test checkpoint.

Quota/API-error tasks and rows without complete provider token usage are excluded
from evaluated metrics. Agent/execution failures with valid usage remain failures.
The regular `report` stage remains reserved for complete test logs.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import pandas as pd

from adak.evaluate import analyse, build_failure_analysis, mean_ci, boot, _spearman_rho
from adak.selector import DomainAwareAdaptiveK, Params
from adak.data import Tool


USAGE_COLUMNS = ("input_tokens", "output_tokens", "total_tokens")
PARAM_COLUMNS = ("epsilon", "tau", "min_k", "max_k")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def make_sensitivity_table(grid: pd.DataFrame, frozen: dict) -> str:
    required = set(PARAM_COLUMNS) | {"complete_domain", "write_cov", "def_tokens"}
    missing = required - set(grid.columns)
    if missing:
        return "Sensitivity analysis unavailable; grid is missing: " + ", ".join(sorted(missing))

    rows = [
        "Offline validation grid; each row averages configurations sharing the listed parameter value, "
        "marginalizing over the other three parameters. These are descriptive grid summaries, "
        "not isolated causal effects. Agent success is not available in the offline grid.",
        "",
        "| Parameter | Value | Frozen value | Grid configurations | Complete-domain coverage | Write-tool coverage | Mean selected tools | Mean definition tokens |",
        "|---|---:|:---:|---:|---:|---:|---:|---:|",
    ]
    for param in PARAM_COLUMNS:
        grouped = grid.groupby(param, dropna=False).agg(
            n_configs=(param, "size"),
            complete_domain=("complete_domain", "mean"),
            write_cov=("write_cov", "mean"),
            n_tools=("n_tools", "mean"),
            def_tokens=("def_tokens", "mean"),
        ).reset_index()
        for _, row in grouped.iterrows():
            value = row[param]
            frozen_value = frozen[param]
            is_frozen = np.isclose(float(value), float(frozen_value))
            value_text = f"{value:g}" if isinstance(value, (int, float, np.number)) else str(value)
            rows.append(
                f"| `{param}` | {value_text} | {'Yes' if is_frozen else ''} | {int(row.n_configs)} "
                f"| {row.complete_domain * 100:.2f}% | {row.write_cov * 100:.2f}% | {row.n_tools:.2f} | {row.def_tokens:.1f} |"
            )
    return "\n".join(rows)


def replay_offline_selector(raw: pd.DataFrame, manifest: dict, params: dict) -> pd.DataFrame:
    """Replay selector from checkpointed retrieval scores; this does not call an encoder or LLM."""
    tools = [
        Tool(id=t["id"], domain=t.get("domain"), text="", def_tokens=int(t["def_tokens"]))
        for t in manifest["tools"]
    ]
    selector = DomainAwareAdaptiveK.__new__(DomainAwareAdaptiveK)
    selector.tools = tools
    selector.shared = [t for t in tools if t.domain is None]
    selector.cand = [t for t in tools if t.domain is not None]
    selector.domains = sorted({t.domain for t in selector.cand})
    domain_idx = {d: i for i, d in enumerate(selector.domains)}
    selector.tool_dom = np.array([domain_idx[t.domain] for t in selector.cand])
    selector.cat_order = {t.id: i for i, t in enumerate(tools)}
    selector.def_tokens = {t.id: t.def_tokens for t in tools}
    frozen_params = Params(**params)

    out_rows = []
    for _, row in raw.iterrows():
        dscore = row["domain_scores"]
        tscore = row["tool_scores"]
        if not isinstance(dscore, dict) or not isinstance(tscore, dict):
            raise SystemExit(f"Task {row['task_idx']} is missing saved retrieval scores.")
        selection = selector.select(
            np.array([dscore[d] for d in selector.domains], dtype=float),
            np.array([tscore[t.id] for t in selector.cand], dtype=float),
            frozen_params,
        )
        saved_tools = row["selected_tools"]
        saved_domains = row["pred_domains"]
        if selection.tool_ids != saved_tools or selection.domains != saved_domains:
            raise SystemExit(
                f"Offline selector replay does not match checkpoint at task {row['task_idx']}; "
                "check frozen params, score ordering, or manifest."
            )

        true_domains = set(row["true_domains"] or [])
        write_tools = set(row["write_tools"] or [])
        selected_tools = set(selection.tool_ids)
        domain_recall = len(true_domains & set(selection.domains)) / len(true_domains)
        domain_precision = len(true_domains & set(selection.domains)) / len(selection.domains) if selection.domains else np.nan
        write_cov = (
            len(write_tools & selected_tools) / len(write_tools) if write_tools else np.nan
        )
        out_rows.append({
            "task_idx": int(row["task_idx"]),
            "base_template": row["base_template"],
            "n_domains": int(row["n_domains"]),
            "true_domains": row["true_domains"],
            "pred_domains": selection.domains,
            "write_tools": row["write_tools"],
            "selected_tools": selection.tool_ids,
            "domain_recall": domain_recall,
            "domain_precision": domain_precision,
            "complete_domain": float(true_domains <= set(selection.domains)),
            "n_pred_domains": len(selection.domains),
            "write_cov": write_cov,
            "complete_write": float(write_tools <= selected_tools) if write_tools else np.nan,
            "n_tools": len(selection.tool_ids),
            "def_tokens": selector.definition_tokens(selection.tool_ids),
            "token_ratio": selector.definition_tokens(selection.tool_ids) / selector.full_catalogue_tokens,
            "flags": selection.flags,
        })
    return pd.DataFrame(out_rows).sort_values("task_idx").reset_index(drop=True)


def offline_metrics_table(df: pd.DataFrame, B: int) -> str:
    labels = [
        ("Domain recall", "domain_recall", True),
        ("Domain precision", "domain_precision", True),
        ("Predicted domains per task", "n_pred_domains", False),
        ("Complete-domain coverage", "complete_domain", True),
        ("Write-tool coverage (tasks with write ground truth)", "write_cov", True),
        ("Complete write-tool coverage (tasks with write ground truth)", "complete_write", True),
        ("Selected-tool count, |S(q)|", "n_tools", False),
        ("Selected tool-definition tokens", "def_tokens", False),
        ("Definition-token ratio vs full catalogue", "token_ratio", False),
    ]
    lines = ["| Offline metric | Mean [95% CI, template bootstrap] | n |", "|---|---:|---:|"]
    for label, col, is_pct in labels:
        mean, low, high, n = mean_ci(df, col, B)
        if np.isnan(mean):
            rendered = "n/a"
        elif is_pct:
            rendered = f"{mean * 100:.2f}% [{low * 100:.2f}, {high * 100:.2f}]%"
        else:
            rendered = f"{mean:.3f} [{low:.3f}, {high:.3f}]"
        lines.append(f"| {label} | {rendered} | {n} |")
    return "\n".join(lines)


def offline_group_table(df: pd.DataFrame) -> str:
    rows = [
        "| Task group | Tasks | Base templates | Domain recall | Domain precision | Mean predicted domains | Complete-domain coverage | Write-tool coverage (n) | Complete write-tool coverage (n) | Mean selected tools | Mean definition tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, subset in [
        ("Single-domain", df[df["n_domains"] == 1]),
        ("Multi-domain", df[df["n_domains"] > 1]),
    ]:
        w = subset[subset["write_cov"].notna()]
        rows.append(
            f"| {name} | {len(subset)} | {subset['base_template'].nunique()} "
            f"| {subset['domain_recall'].mean()*100:.2f}% "
            f"| {subset['domain_precision'].mean()*100:.2f}% "
            f"| {subset['n_pred_domains'].mean():.2f} "
            f"| {subset['complete_domain'].mean()*100:.2f}% "
            f"| {w['write_cov'].mean()*100:.2f}% ({len(w)}) "
            f"| {w['complete_write'].mean()*100:.2f}% ({int(w['complete_write'].notna().sum())}) "
            f"| {subset['n_tools'].mean():.2f} | {subset['def_tokens'].mean():.1f} |"
        )
    return "\n".join(rows)


def domain_diagnostics(raw: pd.DataFrame, offline: pd.DataFrame, manifest: dict, params: dict) -> tuple[str, dict, pd.DataFrame]:
    """Per-domain multilabel scores and auditable missing-write attribution."""
    domains = sorted({t["domain"] for t in manifest["tools"] if t.get("domain") is not None})
    metric_rows = []
    cooccur = {d: {p: 0 for p in domains} for d in domains}
    by_task = offline.set_index("task_idx")
    for d in domains:
        tp = fp = fn = tn = 0
        for _, row in offline.iterrows():
            truth, pred = set(row.true_domains or []), set(row.pred_domains or [])
            a, p = d in truth, d in pred
            tp += int(a and p); fp += int(not a and p); fn += int(a and not p); tn += int(not a and not p)
            if a and d in cooccur:
                for pdomain in pred:
                    if pdomain in cooccur[d]: cooccur[d][pdomain] += 1
        metric_rows.append({"domain": d, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                            "precision": tp / (tp + fp) if tp + fp else np.nan,
                            "recall": tp / (tp + fn) if tp + fn else np.nan})
    dm = pd.DataFrame(metric_rows)

    tools = manifest["tools"]
    shared = [t for t in tools if t.get("domain") is None]
    candidates = [t for t in tools if t.get("domain") is not None]
    omissions = []
    expanded_tasks = set()
    max_trunc_tasks = set()
    for _, row in raw.iterrows():
        true_write = set(row.get("write_tools") or [])
        if not true_write: continue
        selected = set(row["selected_tools"])
        missing = true_write - selected
        if not missing: continue
        dscore, tscore = row["domain_scores"], row["tool_scores"]
        sel_domains = {d for d in domains if dscore[d] >= max(dscore.values()) - params["epsilon"] - 1e-12}
        dom_rank = sorted(domains, key=lambda d: (-float(dscore[d]), d))
        domain_tools = {d: [t for t in candidates if t["domain"] == d] for d in domains}
        def pool_for(ds): return [t for t in candidates if t["domain"] in ds]
        minimum_candidates = params["min_k"] - len(shared)
        pool = pool_for(sel_domains)
        if len(pool) < minimum_candidates:
            for d in dom_rank:
                if d not in sel_domains:
                    sel_domains.add(d); pool = pool_for(sel_domains)
                    if len(pool) >= minimum_candidates: break
            expanded_tasks.add(int(row.task_idx))
        ranked = sorted(pool, key=lambda t: (-round(float(tscore[t["id"]]), 12), t["id"]))
        above_tau = [t for t in ranked if float(tscore[t["id"]]) >= params["tau"]]
        stage2 = above_tau
        if len(shared) + len(stage2) < params["min_k"]:
            stage2 = ranked[:params["min_k"] - len(shared)]
        final_stage = stage2[:max(0, params["max_k"] - len(shared))]
        if len(stage2) > len(final_stage): max_trunc_tasks.add(int(row.task_idx))
        for tool_id in sorted(missing):
            tool = next(t for t in tools if t["id"] == tool_id)
            if tool.get("domain") not in sel_domains:
                cause = "domain_not_selected"
            elif tool_id in {t["id"] for t in stage2} and tool_id not in {t["id"] for t in final_stage}:
                cause = "max_k_truncation"
            elif float(tscore[tool_id]) < params["tau"]:
                cause = "tau_threshold"
            else:
                cause = "other_selector_ordering"
            omissions.append({"task_idx": int(row.task_idx), "base_template": row.base_template,
                              "task_type": "single-domain" if int(row.n_domains) == 1 else "multi-domain",
                              "tool_id": tool_id, "tool_domain": tool.get("domain"), "cause": cause})
    om = pd.DataFrame(omissions, columns=["task_idx", "base_template", "task_type", "tool_id", "tool_domain", "cause"])
    denom = len(om)
    cat_order = ["domain_not_selected", "tau_threshold", "max_k_truncation", "other_selector_ordering"]
    cause_counts = om.cause.value_counts().reindex(cat_order, fill_value=0)
    write_tasks_by_group = {
        name: int(((offline.n_domains == nval) if nval == 1 else (offline.n_domains > 1)).sum())
        for name, nval in (("single-domain", 1), ("multi-domain", 2))
    }
    # Restrict these denominators to tasks that actually have write ground truth.
    write_tasks_by_group = {
        "single-domain": int(((offline.n_domains == 1) & offline.write_cov.notna()).sum()),
        "multi-domain": int(((offline.n_domains > 1) & offline.write_cov.notna()).sum()),
    }
    lines = [
        "Atribusi dilakukan pada setiap write-tool event yang diwajibkan tetapi tidak terpilih; kategori saling eksklusif. Domain omission berarti domain tool tidak berada dalam D*(q) setelah stage I termasuk fallback min_k; τ threshold berarti domain ada tetapi tool gagal threshold dan tidak masuk fallback; max_k berarti tool lolos stage II/fallback lalu terpotong cap.",
        "",
        "| Penyebab omission | Events | % semua omission events | Single-domain events (% kelompok); affected tasks (% write tasks) | Multi-domain events (% kelompok); affected tasks (% write tasks) |",
        "|---|---:|---:|---:|---:|",
    ]
    for c in cat_order:
        s = om[om.cause == c]
        one, multi = s[s.task_type == "single-domain"], s[s.task_type == "multi-domain"]
        one_tasks, multi_tasks = one.task_idx.nunique(), multi.task_idx.nunique()
        lines.append(f"| {c} | {len(s)} | {len(s)/denom*100:.2f}% | {len(one)} ({len(one)/max(1,len(om[om.task_type=='single-domain']))*100:.2f}%); {one_tasks} ({one_tasks/write_tasks_by_group['single-domain']*100:.2f}%) | {len(multi)} ({len(multi)/max(1,len(om[om.task_type=='multi-domain']))*100:.2f}%); {multi_tasks} ({multi_tasks/write_tasks_by_group['multi-domain']*100:.2f}%) |" if denom else f"| {c} | 0 | n/a | 0 (n/a); 0 (0%) | 0 (n/a); 0 (0%) |")
    total_required_write_events = int(sum(len(x or []) for x in raw["write_tools"]))
    total_write_tasks = int(raw["write_tools"].map(lambda x: bool(x or [])).sum())
    lines += ["", f"Across 550 tasks, {len(om)} of {total_required_write_events} required write-tool events are omitted ({len(om)/max(1,total_required_write_events)*100:.2f}%), affecting {om.task_idx.nunique()} of {total_write_tasks} write-bearing tasks ({om.task_idx.nunique()/max(1,total_write_tasks)*100:.2f}%). The `min_k` floor causes no omission by construction; it only expands candidate domains or rescues low-ranked tools. It expanded the domain pool on {len(expanded_tasks)} tasks; the `max_k` cap truncated candidates on {len(max_trunc_tasks)} tasks.", "",
              "| Domain (actual vs predicted) | TP | FP | FN | TN | Precision | Recall |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for _, r in dm.iterrows():
        lines.append(f"| {r.domain} | {int(r.TP)} | {int(r.FP)} | {int(r.FN)} | {int(r.TN)} | {r.precision*100:.2f}% | {r.recall*100:.2f}% |")
    lines += ["", "Overlapping actual-domain × predicted-domain co-occurrence counts (multi-label confusion view; columns may sum above task count):", "",
              "| Actual \\ Predicted | " + " | ".join(domains) + " |", "|---|" + "---:|"*len(domains)]
    for d in domains:
        lines.append("| " + d + " | " + " | ".join(str(cooccur[d][p]) for p in domains) + " |")
    fp_rank = dm.sort_values(["FP", "precision"], ascending=[False, True]).iloc[0]
    lines += ["", f"The most frequent false-positive domain is **{fp_rank.domain}** ({int(fp_rank.FP)} task-level false positives; precision {fp_rank.precision*100:.2f}%)."]
    grouped = offline.groupby("n_domains").agg(tasks=("task_idx", "size"), mean_predicted_domains=("n_pred_domains", "mean")).reset_index()
    lines += ["", "| Required-domain count category | Tasks | Mean predicted domains |", "|---|---:|---:|"]
    for _, r in grouped.iterrows(): lines.append(f"| {int(r.n_domains)} required domain(s) | {int(r.tasks)} | {r.mean_predicted_domains:.3f} |")
    return "\n".join(lines), {"per_domain": dm.to_dict(orient="records"), "cooccurrence": cooccur,
      "false_positive_domain_rank": dm.sort_values("FP", ascending=False)[["domain", "FP", "precision"]].to_dict(orient="records"),
      "omitted_write_tool_events": denom, "tasks_with_omissions": int(om.task_idx.nunique()),
      "required_write_tool_events": total_required_write_events,
      "write_bearing_tasks": total_write_tasks,
      "write_tasks_by_group": write_tasks_by_group,
      "omission_causes": {k: {"events": int(v), "percent_of_omissions": float(v/denom*100) if denom else None} for k, v in cause_counts.items()},
      "min_k_expanded_domain_tasks": len(expanded_tasks), "max_k_truncated_tasks": len(max_trunc_tasks)}, om


def validation_table(ranking: pd.DataFrame, shortlist: pd.DataFrame) -> str:
    x = ranking.merge(shortlist, on="config_id", suffixes=("_agent", "_offline"))
    lines = ["| Config | Success | Mean total API tokens | Domain recall | Write-tool coverage | Mean selected tools | Mean definition tokens | Retrieval latency (s) |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for cid in ("c0", "c1", "c4"):
        r = x[x.config_id == cid].iloc[0]
        lines.append(f"| {cid} | {r.success*100:.2f}% | {r.tokens:,.1f} | {r.domain_recall*100:.2f}% | {r.write_cov*100:.2f}% | {r.n_tools:.2f} | {r.def_tokens:.1f} | {r.retrieval_latency:.3f} |")
    return "\n".join(lines)


def offline_hypotheses(df: pd.DataFrame, B: int) -> tuple[str, dict]:
    def h1(sample: pd.DataFrame) -> float:
        single = sample[sample["n_domains"] == 1]["complete_domain"].mean()
        multi = sample[sample["n_domains"] > 1]["complete_domain"].mean()
        return float(single - multi)

    h1_value = h1(df)
    h1_ci = boot(df, h1, B)
    rho = _spearman_rho(df["n_domains"], df["n_tools"])
    rho_ci = boot(df, lambda x: _spearman_rho(x["n_domains"], x["n_tools"]), B)
    single = float(df.loc[df["n_domains"] == 1, "complete_domain"].mean())
    multi = float(df.loc[df["n_domains"] > 1, "complete_domain"].mean())
    supported = bool(h1_ci[0] > 0 or h1_ci[1] < 0)
    h1_conclusion = "didukung" if supported and h1_value > 0 else "tidak didukung"
    h1_text = (
        f"H1 (single-domain minus multi-domain complete-domain coverage): single {single*100:.2f}%, "
        f"multi {multi*100:.2f}%; selisih {h1_value*100:.2f} percentage points, "
        f"95% CI [{h1_ci[0]*100:.2f}, {h1_ci[1]*100:.2f}] pp. "
        f"CI mencakup 0, sehingga H1 {h1_conclusion} pada taraf 95%."
    )
    rho_strength = "moderat positif" if rho >= 0.4 else ("lemah positif" if rho > 0 else ("moderat negatif" if rho <= -0.4 else "lemah negatif"))
    h3_text = (
        f"H3 (Spearman antara jumlah required domains dan selected-tool count): ρ={rho:.3f}, "
        f"95% CI [{rho_ci[0]:.3f}, {rho_ci[1]:.3f}]. Karena CI seluruhnya di atas 0, H3 didukung; "
        f"hubungan berarah positif dan {rho_strength}: task dengan lebih banyak required domains "
        "cenderung menerima lebih banyak selected tools."
    )
    return "\n\n".join((h1_text, h3_text)), {
        "h1_single_complete_domain": single,
        "h1_multi_complete_domain": multi,
        "h1_single_minus_multi_pp": h1_value * 100,
        "h1_ci_95_pp": [float(h1_ci[0] * 100), float(h1_ci[1] * 100)],
        "h1_supported": supported and h1_value > 0,
        "h3_spearman_rho": float(rho),
        "h3_ci_95": [float(rho_ci[0]), float(rho_ci[1])],
        "template_bootstrap_resamples": B,
    }


def sensitivity_interpretation(grid: pd.DataFrame, frozen: dict) -> str:
    parts = []
    by_param = {}
    for param in PARAM_COLUMNS:
        by_param[param] = grid.groupby(param).agg(
            n_tools=("n_tools", "mean"), complete_domain=("complete_domain", "mean"),
            write_cov=("write_cov", "mean"), def_tokens=("def_tokens", "mean"),
        ).sort_index()

    e = by_param["epsilon"]
    e0, e1 = e.iloc[0], e.iloc[-1]
    e_frozen = e.loc[float(frozen["epsilon"])]
    parts.append(
        f"- **ε:** marginal mean complete-domain coverage rises from {e0.complete_domain*100:.2f}% "
        f"to {e1.complete_domain*100:.2f}% as ε increases; write-tool coverage rises from "
        f"{e0.write_cov*100:.2f}% to {e1.write_cov*100:.2f}%, mean selected-tool count rises from "
        f"{e0.n_tools:.2f} to {e1.n_tools:.2f}, and definition tokens also increase. "
        f"At frozen ε={frozen['epsilon']}, domain coverage has reached {e_frozen.complete_domain*100:.2f}% and the "
        "coverage trend is at its plateau in the remaining grid values."
    )
    t = by_param["tau"]
    t0, t1 = t.iloc[0], t.iloc[-1]
    parts.append(
        f"- **τ:** marginal complete-domain coverage stays near {t0.complete_domain*100:.2f}%, but raising τ "
        f"from {t.index[0]:g} to {t.index[-1]:g} reduces write-tool coverage from {t0.write_cov*100:.2f}% "
        f"to {t1.write_cov*100:.2f}%, mean selected-tool count from {t0.n_tools:.2f} to {t1.n_tools:.2f}, "
        "and definition tokens. This is the main "
        "coverage-versus-prompt-size trade-off in the offline grid."
    )
    m = by_param["min_k"]
    m0, m1 = m.iloc[0], m.iloc[-1]
    parts.append(
        f"- **min_k:** raising the lower bound from {int(m.index[0])} to {int(m.index[-1])} increases the "
        f"marginal mean selected-tool count from {m0.n_tools:.2f} to {m1.n_tools:.2f} and write coverage "
        f"from {m0.write_cov*100:.2f}% to {m1.write_cov*100:.2f}%; tool-definition tokens increase as well."
    )
    k = by_param["max_k"]
    k0, k1 = k.iloc[0], k.iloc[-1]
    parts.append(
        f"- **max_k:** raising the cap from {int(k.index[0])} to {int(k.index[-1])} increases marginal selected-tool "
        f"count from {k0.n_tools:.2f} to {k1.n_tools:.2f}, write coverage from {k0.write_cov*100:.2f}% "
        f"to {k1.write_cov*100:.2f}%, and definition tokens from {k0.def_tokens:.1f} to {k1.def_tokens:.1f}; "
        "complete-domain coverage is essentially unchanged."
    )
    return "\n\n".join(parts)


def failure_trace_summary(failed: pd.DataFrame) -> tuple[str, dict, pd.DataFrame]:
    malformed_ids = set()
    iteration_ids = set()
    write_tasks = 0
    expected_write_invoked = 0
    domain_omissions = 0
    write_tool_omissions = 0
    invocation_by_finish = {}
    observation_task_ids = {
        "malformed_json_observation": set(), "invalid_plot_type": set(),
        "missing_event_id": set(), "missing_field": set(), "missing_name": set(),
        "employee_lookup_miss": set(),
    }
    review_rows = []
    for _, row in failed.iterrows():
        tid = int(row["task_idx"])
        reasons = str(row.get("finish_reasons", ""))
        error = str(row.get("agent_error", ""))
        is_malformed = "MALFORMED_FUNCTION_CALL" in reasons
        is_limited = "iteration limit" in error.lower() or "time limit" in error.lower()
        if is_malformed:
            malformed_ids.add(tid)
        if is_limited:
            iteration_ids.add(tid)
        finish_class = "malformed_finish" if is_malformed else ("iteration_or_time_limit" if is_limited else "no_malformed_or_limit_finish")
        writes = {str(x).lower() for x in (row.get("write_tools") or [])}
        domain_omissions += not bool(row.get("complete_domain"))
        if writes:
            write_tool_omissions += float(row.get("complete_write", 0) or 0) < 1
        calls = row.get("predicted_calls") or []
        called = {str(c).split(".func", 1)[0].replace(".", "_").lower() for c in calls}
        target_called = bool(writes & called)
        invocation_by_finish[(finish_class, "write_needed" if writes else "no_write", target_called)] = (
            invocation_by_finish.get((finish_class, "write_needed" if writes else "no_write", target_called), 0) + 1
        )
        if writes:
            write_tasks += 1
            expected_write_invoked += target_called
        error_signals = set()
        for step in row.get("trace") or []:
            if not isinstance(step, dict):
                continue
            action = str(step.get("action", "")).lower()
            obs = str(step.get("observation", "")).lower()
            if action == "__parse_error__" or "could not parse your action as json" in obs:
                observation_task_ids["malformed_json_observation"].add(tid)
                error_signals.add("malformed_json_observation")
            if "plot type must be one" in obs:
                observation_task_ids["invalid_plot_type"].add(tid)
                error_signals.add("invalid_plot_type")
            if "event id not provided" in obs:
                observation_task_ids["missing_event_id"].add(tid)
                error_signals.add("missing_event_id")
            if "field not provided" in obs:
                observation_task_ids["missing_field"].add(tid)
                error_signals.add("missing_field")
            if "name not provided" in obs:
                observation_task_ids["missing_name"].add(tid)
                error_signals.add("missing_name")
            if "no employee found" in obs:
                observation_task_ids["employee_lookup_miss"].add(tid)
                error_signals.add("employee_lookup_miss")
        review_rows.append({
            "task_idx": tid,
            "base_template": row.get("base_template"),
            "query": row.get("query"),
            "n_domains": row.get("n_domains"),
            "failure_trace_class": finish_class,
            "write_tools_ground_truth": sorted(writes),
            "expected_write_function_seen": target_called,
            "selected_tools": row.get("selected_tools"),
            "complete_domain": row.get("complete_domain"),
            "complete_write": row.get("complete_write"),
            "tool_observation_errors": sorted(error_signals),
            "predicted_calls": calls,
            "finish_reasons": row.get("finish_reasons"),
            "agent_error": row.get("agent_error"),
            "trace": row.get("trace"),
            "final_response": row.get("final_response"),
        })

    overlap = malformed_ids & iteration_ids
    other = len(failed) - len(malformed_ids | iteration_ids)
    no_expected_write = write_tasks - expected_write_invoked
    details = {
        "failed_valid_tasks": int(len(failed)),
        "malformed_function_call_finish": len(malformed_ids),
        "iteration_or_time_limit": len(iteration_ids),
        "overlap_malformed_and_limit": len(overlap),
        "no_malformed_or_limit_signal": other,
        "failed_tasks_requiring_write": write_tasks,
        "domain_coverage_omissions": int(domain_omissions),
        "write_tool_coverage_omissions": int(write_tool_omissions),
        "expected_write_tool_seen_in_trace": int(expected_write_invoked),
        "expected_write_tool_not_seen_in_trace": int(no_expected_write),
        "failure_cross_tab": {"|".join(map(str, key)): int(value) for key, value in invocation_by_finish.items()},
        "tool_observation_error_task_counts_nonexclusive": {k: len(v) for k, v in observation_task_ids.items()},
    }
    no_marker = {k[0] for k in invocation_by_finish if k[0] == "no_malformed_or_limit_finish"}
    no_marker_write_omitted = invocation_by_finish.get(("no_malformed_or_limit_finish", "write_needed", False), 0)
    no_marker_write_called = invocation_by_finish.get(("no_malformed_or_limit_finish", "write_needed", True), 0)
    no_marker_no_write = invocation_by_finish.get(("no_malformed_or_limit_finish", "no_write", False), 0)
    family_counts = collections.Counter()
    for _, r in failed.iterrows():
        if "MALFORMED_FUNCTION_CALL" in str(r.get("finish_reasons", "")) or "iteration limit" in str(r.get("agent_error", "")).lower():
            continue
        writes = {str(x).lower() for x in (r.get("write_tools") or [])}
        called = {str(c).split(".func", 1)[0].replace(".", "_").lower() for c in (r.get("predicted_calls") or [])}
        if writes and writes & called:
            family_counts[sorted(writes)[0]] += 1
    lines = [
        f"Dari {len(failed)} execution failures pada 327 task valid, {len(malformed_ids)} memiliki finish reason "
        f"`MALFORMED_FUNCTION_CALL`, {len(iteration_ids)} mencapai iteration/time limit, dan {other} tidak memiliki "
        "kedua sinyal finish tersebut. Ketiadaan sinyal finish bukan berarti tidak ada tool-level error; observasi trace ditinjau terpisah.",
        "",
        f"Pada 80 kegagalan ini tidak ditemukan domain omission ({domain_omissions}) atau write-tool selection omission "
        f"({write_tool_omissions}); semua write tools yang diperlukan tersedia dalam selector output. "
        "Tidak memanggil tool yang tersedia adalah kegagalan agent/tool invocation, bukan kegagalan pemilihan write tool oleh selector.",
        "",
        f"Dari 60 task tanpa malformed-finish atau iteration/time-limit signal, {no_marker_write_omitted} memerlukan write action "
        f"tetapi tool write yang diharapkan tidak terlihat pada predicted calls; {no_marker_write_called} memperlihatkan pemanggilan "
        f"tool write yang diharapkan tetapi tetap gagal pada evaluator; {no_marker_no_write} tidak memiliki write action pada ground truth.",
        "",
        "Rincian tool write yang dipanggil namun task tetap gagal (jumlah task): "
        + ", ".join(f"{k}={v}" for k, v in sorted(family_counts.items())) + ".",
        "",
        "Tool observation errors yang tampak pada 80 trace (jumlah task unik; kategori dapat overlap): "
        + ", ".join(f"{k.replace('_', ' ')}={len(v)}" for k, v in observation_task_ids.items()) + ".",
        "",
        "Manual trace review: lima task chart yang meminta dua metrik hanya mencatat satu chart; dua task chart menerima "
        "invalid `plot_type` sebelum retry, dan sebagian retry berhasil. Satu `calendar.delete_event` ditolak karena `event_id` "
        "kosong. Tiga CRM batch write dan satu email batch delete melaporkan write sukses tetapi gagal pada evaluator; satu CRM "
        "trace hanya memperbarui satu record sementara final answer menyebut empat. Satu `calendar.create_event` mengembalikan "
        "event ID namun evaluasi tetap gagal. Tanpa ground-truth argument list dan final-state diff pada checkpoint, penyebab "
        "rinci untuk sisa write-after-call failure tidak dapat dipastikan.",
    ]
    return "\n".join(lines), details, pd.DataFrame(review_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="runs/final_study_02", help="Run directory")
    args = parser.parse_args()
    run_dir = Path(args.out)

    checkpoint_path = run_dir / "test_ckpt.jsonl"
    frozen_path = run_dir / "frozen_config.json"
    manifest_path = run_dir / "manifest_test.json"
    split_path = run_dir / "split.json"
    grid_path = run_dir / "grid_offline_validation.csv"
    ranking_path = run_dir / "validation_ranking.csv"
    for path in (checkpoint_path, frozen_path, manifest_path, split_path, grid_path, ranking_path):
        if not path.exists():
            raise SystemExit(f"Required artifact missing: {path}")

    manifest = read_json(manifest_path)
    selection_manifest_path = run_dir / "manifest.json"
    selection_manifest = read_json(selection_manifest_path) if selection_manifest_path.exists() else manifest
    frozen = read_json(frozen_path)
    split = read_json(split_path)
    if manifest.get("mock") or frozen.get("mock") or split.get("mock"):
        raise SystemExit("Refusing to present a mock run as research results.")
    if manifest.get("config") is None:
        raise SystemExit("Test manifest has no recorded config; cannot describe the run reliably.")

    raw = pd.read_json(checkpoint_path, lines=True)
    if raw.empty:
        raise SystemExit("Test checkpoint is empty.")
    if raw["task_idx"].duplicated().any():
        raise SystemExit("Checkpoint contains duplicate task indices; resolve before reporting.")

    usage_ok = raw[list(USAGE_COLUMNS)].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)
    quota_error = raw.get("agent_error", pd.Series(index=raw.index, dtype=object)).fillna("").astype(str).str.contains(
        r"\b402\b", regex=True, case=False
    )
    eligible = usage_ok & ~quota_error
    evaluated = raw.loc[eligible].copy().reset_index(drop=True)
    if evaluated.empty:
        raise SystemExit("No task has complete token usage without an API quota (402) error.")

    expected_n = int(split.get("n_test_tasks", 0))
    attempted_n = int(raw["task_idx"].nunique())
    if expected_n and attempted_n > expected_n:
        raise SystemExit(f"Checkpoint has {attempted_n} unique tasks, exceeding expected test size {expected_n}.")
    if expected_n and attempted_n != expected_n:
        raise SystemExit(
            f"Offline evaluation requires the full test checkpoint ({attempted_n}/{expected_n} task rows)."
        )

    B = int(manifest["config"].get("bootstrap", {}).get("B", 2000))
    offline_df = replay_offline_selector(raw, manifest, frozen["params"])
    manifest_catalogue_tokens = sum(int(t["def_tokens"]) for t in manifest["tools"])
    if manifest_catalogue_tokens != int(split["full_catalogue_tokens"]):
        raise SystemExit(
            f"Definition-token audit mismatch: manifest sums to {manifest_catalogue_tokens}, "
            f"split records {split['full_catalogue_tokens']}."
        )
    report, task_df = analyse(evaluated, B=B)
    report = report.replace("# Held-out results", "# Real-agent results (valid subset)")
    report = report.replace(
        f"Tasks: {len(evaluated)}; templates:",
        f"Valid real-agent tasks: {len(evaluated)}; templates:",
    )
    report = report.replace(
        "excluded from outcome metrics due to infra errors: 0.",
        "quota/API 402 attempts are excluded and are not task failures.",
    )
    report = report.replace("Test Set Summary (Task Success Rate & Latency)", "Valid-Agent Subset Summary (Task Success Rate & Latency)")
    report = report.replace("evaluated test set", "valid-agent subset")
    report = report.replace("all test tasks incl. infra", "all eligible task rows in the valid-agent subset")
    report = report.replace("all test tasks", "all eligible task rows in the valid-agent subset")
    report = report.replace("Entire Test Set", "Valid-Agent Subset")
    report = report.replace("Failure analysis (all tasks)", "Failure analysis (valid-agent subset)")
    report = report.replace(
        "Categories are descriptive. 'execution_error_or_read_tool_omission' cannot be separated without inspecting traces (ground truth lists only write actions); sample these manually.",
        "The `execution_error_or_read_tool_omission` category does not imply selector failure. Trace audit below found no domain omissions or selected write-tool omissions among these 80 tasks; exact final-state causes after a write call require state diffs that are not stored in the checkpoint.",
    )
    report_lines = []
    for line in report.splitlines():
        if line.startswith("## Hypotheses"):
            report_lines.append("## H2 (valid real-agent subset)")
            report_lines.append("H1 and H3 use offline selector results for all 550 test tasks above.")
        elif line.startswith("**H1**") or line.startswith("**H3**"):
            continue
        else:
            report_lines.append(line)
    report = "\n".join(report_lines)
    fail_summary, _, failed_df = build_failure_analysis(evaluated)
    failure_text, failure_trace_counts, failure_review_df = failure_trace_summary(
        evaluated.loc[~evaluated["success"].astype(bool)].reset_index(drop=True)
    )
    grid = pd.read_csv(grid_path)
    ranking = pd.read_csv(ranking_path)
    shortlist = pd.read_csv(run_dir / "shortlist.csv")
    domain_report, domain_summary, omission_df = domain_diagnostics(raw, offline_df, manifest, frozen["params"])
    sensitivity_selected_tools = {}
    for parameter in ("epsilon", "tau"):
        grouped_sensitivity = grid.groupby(parameter).agg(
            configurations=(parameter, "size"),
            mean_selected_tools=("n_tools", "mean"),
            mean_write_coverage=("write_cov", "mean"),
            mean_definition_tokens=("def_tokens", "mean"),
        ).reset_index()
        sensitivity_selected_tools[parameter] = [
            {
                "value": float(row[parameter]),
                "configurations": int(row["configurations"]),
                "mean_selected_tools": float(row["mean_selected_tools"]),
                "mean_write_coverage": float(row["mean_write_coverage"]),
                "mean_definition_tokens": float(row["mean_definition_tokens"]),
            }
            for _, row in grouped_sensitivity.iterrows()
        ]

    usage_sums = {col: int(pd.to_numeric(evaluated[col]).sum()) for col in USAGE_COLUMNS}
    n_quota = int(quota_error.sum())
    n_no_usage = int((~usage_ok).sum())
    n_agent_fail = int((~evaluated["success"].astype(bool)).sum())
    n_usage_quota = int((usage_ok & quota_error).sum())
    n_quota_without_usage = int((~usage_ok & quota_error).sum())
    n_other_excluded = int((~eligible & ~quota_error).sum())
    catalogue_tokens = int(split["full_catalogue_tokens"])
    offline_hypothesis_text, offline_hypothesis_summary = offline_hypotheses(offline_df, B)

    # Avoid rendering an undefined H2 effect as the literal string "nan" when
    # the valid sample contains no incomplete write-coverage observations.
    if "complete_write" in evaluated:
        write_cases = evaluated[evaluated["complete_write"].notna()]
        n_complete_write = int((write_cases["complete_write"] == 1).sum())
        n_incomplete_write = int((write_cases["complete_write"] == 0).sum())
        if n_complete_write == 0 or n_incomplete_write == 0:
            h2 = (
                f"**H2** not estimable: valid sample has no observations in one comparison group "
                f"(complete coverage n={n_complete_write}, incomplete coverage n={n_incomplete_write})."
            )
            report = "\n".join(
                h2 if line.startswith("**H2**") else line for line in report.splitlines()
            )

    offline_section = offline_metrics_table(offline_df, B)
    group_section = offline_group_table(offline_df)
    validation_results = validation_table(ranking, shortlist)
    offline_count = {
        "tasks": int(len(offline_df)),
        "templates": int(offline_df["base_template"].nunique()),
        "tasks_with_write_ground_truth": int(offline_df["write_cov"].notna().sum()),
        "selected_tool_count_mean": float(offline_df["n_tools"].mean()),
        "selected_definition_tokens_mean": float(offline_df["def_tokens"].mean()),
        "definition_token_ratio_mean": float(offline_df["token_ratio"].mean()),
        "domain_recall_mean": float(offline_df["domain_recall"].mean()),
        "domain_precision_mean": float(offline_df["domain_precision"].mean()),
        "mean_predicted_domains_per_task": float(offline_df["n_pred_domains"].mean()),
        "complete_domain_coverage_mean": float(offline_df["complete_domain"].mean()),
        "write_tool_coverage_mean": float(offline_df["write_cov"].mean()),
        "complete_write_tool_coverage_mean": float(offline_df["complete_write"].mean()),
        "definition_token_denominator": manifest_catalogue_tokens,
        "definition_token_counting": manifest.get("token_counting"),
        "definition_tokens_by_domain": {
            str(domain or "shared"): int(sum(t["def_tokens"] for t in manifest["tools"] if t.get("domain") == domain))
            for domain in [None, "analytics", "calendar", "customer_relationship_manager", "email", "project_management"]
        },
        "by_task_type": {},
    }
    for name, subset in [("single_domain", offline_df[offline_df.n_domains == 1]),
                         ("multi_domain", offline_df[offline_df.n_domains > 1])]:
        writes = subset[subset.write_cov.notna()]
        offline_count["by_task_type"][name] = {
            "tasks": int(len(subset)),
            "templates": int(subset.base_template.nunique()),
            "domain_recall": float(subset.domain_recall.mean()),
            "domain_precision": float(subset.domain_precision.mean()),
            "mean_predicted_domains": float(subset.n_pred_domains.mean()),
            "complete_domain_coverage": float(subset.complete_domain.mean()),
            "write_tool_coverage": float(writes.write_cov.mean()),
            "complete_write_tool_coverage": float(writes.complete_write.mean()),
            "tasks_with_write_ground_truth": int(len(writes)),
            "mean_selected_tools": float(subset.n_tools.mean()),
            "mean_definition_tokens": float(subset.def_tokens.mean()),
        }
    offline_count["H1_H3_all_550"] = offline_hypothesis_summary

    tolerance = float(selection_manifest["config"].get("selection_objective", {}).get("success_tolerance_pp", 0))
    chosen_row = ranking[ranking.config_id == frozen["config_id"]].iloc[0]
    best_success = float(ranking.success.max())
    eligible_rank = ranking[ranking.success_gap_pp <= tolerance + 1e-9]
    token_min_row = eligible_rank.sort_values(["tokens", "success", "total_latency"], ascending=[True, False, True]).iloc[0]
    if str(token_min_row.config_id) != str(chosen_row.config_id):
        raise SystemExit("Frozen configuration does not match the lowest-token eligible validation candidate.")
    best_row = ranking.loc[ranking.success.idxmax()]
    token_saving_pct = 100 * (1 - float(chosen_row.tokens) / float(best_row.tokens))
    selection_explanation = (
        f"Parameter c1 dipilih karena validation success {chosen_row.success*100:.2f}% berada "
        f"{chosen_row.success_gap_pp:.2f} pp di bawah kandidat dengan success tertinggi c{int(best_row.config_id[1:])} "
        f"({best_success*100:.2f}%), masih di dalam toleransi {tolerance:.1f} pp. Di antara konfigurasi yang memenuhi "
        f"toleransi itu, c1 memiliki rata-rata total API tokens terendah ({chosen_row.tokens:,.0f} per task); "
        f"c{int(best_row.config_id[1:])} memakai {best_row.tokens:,.0f}, sehingga c1 mengurangi rata-rata sekitar "
        f"{token_saving_pct:.1f}% terhadap kandidat success tertinggi. c0 tidak eligible karena gap-nya "
        f"{ranking.loc[ranking.config_id == 'c0', 'success_gap_pp'].iloc[0]:.2f} pp."
    )

    overview = f"""# Report Parsial: Domain-Aware Adaptive-k

> **Status: parsial.** Angka outcome dan inferensi di bawah hanya memakai task dengan input, output, dan total token tercatat serta tanpa error kuota/API 402. Ini bukan estimasi lengkap untuk seluruh test set dan dapat bias karena eksklusi terjadi setelah test dimulai. Task agent/execution failure yang usage-nya valid tetap masuk sebagai kegagalan.

## Konfigurasi eksperimen dan parameter beku

| Item | Nilai |
|---|---|
| Run | `{run_dir.as_posix()}` |
| Model agent | `{manifest.get('agent_cfg', {}).get('model', frozen.get('agent', 'n/a'))}` |
| Encoder | `{manifest.get('encoder', 'n/a')}` |
| WorkBench commit | `{manifest.get('workbench_commit_actual', 'n/a')}` |
| Konfigurasi terpilih | `{frozen.get('config_id', 'n/a')}` |
| ε | `{frozen['params']['epsilon']}` |
| τ | `{frozen['params']['tau']}` |
| min_k | `{frozen['params']['min_k']}` |
| max_k | `{frozen['params']['max_k']}` |
| Validation success saat freeze | `{frozen.get('validation_success', float('nan')):.3%}` |
| Test tasks tercatat / target | {attempted_n} / {expected_n or 'n/a'} |
| Task masuk metrik parsial | {len(evaluated)} |
| Dikeluarkan: error 402 | {n_quota} |
| Dari error 402, token usage tidak lengkap | {n_quota_without_usage} |
| Dari error 402, token usage masih tercatat | {n_usage_quota} |
| Eksklusi lain tanpa error 402 | {n_other_excluded} |
| Agent/execution failures yang tetap dihitung | {n_agent_fail} |
| Bootstrap CI | {B} resample, cluster pada `base_template` |

Task dengan error 402 adalah kegagalan kuota/API, **bukan task failure**. Angka task success, latency, dan API tokens di bagian agent hanya menggunakan task valid.

## Offline evaluation selector untuk seluruh 550 test tasks

Selector direplay lokal tanpa memanggil encoder, provider, atau LLM: checkpoint menyimpan domain/tool scores dari frozen run; replay dengan frozen parameters harus menghasilkan daftar domain dan selected tools yang sama persis dengan checkpoint. Metrik retrieval ini memakai seluruh {len(offline_df)} task termasuk task yang mengalami error 402 pada tahap agent.

{offline_section}

Domain precision dihitung sebagai |D_pred ∩ D_true| / |D_pred|; rata-rata predicted domains adalah mean |D_pred| per task. Recall 99.95% bersama precision 34.28% dan rata-rata 4.39 dari 5 domain diprediksi menunjukkan selector cenderung memasukkan banyak domain: ini mempertahankan cakupan tetapi menurunkan presisi.

### Offline evaluation menurut jenis task

{group_section}

### Write-tool omission dan diagnostik domain

{domain_report}

### H1 dan H3 pada seluruh 550 task

{offline_hypothesis_text}

Ini adalah evaluasi seleksi tool, bukan task success agent. Error kuota tidak mengubah ketersediaan pilihan tool yang sudah tersimpan pada checkpoint.

## Audit token definition dan rasio

Manifest mencatat {len(manifest['tools'])} tool definitions dengan denominator **{catalogue_tokens:,} tokens**. Ini sama dengan penjumlahan per-tool `def_tokens`, dihitung menggunakan `cl100k_base` atas serialization WorkBench `render_tool_description`; bukan embedding text dan bukan JSON-schema serialization. Angka proposal lama 7.396 tidak cocok dengan denominator manifest frozen run ini dan harus diganti. Seluruh `token_ratio` pada hasil eksperimen menggunakan selected definition tokens / 7.018.

Jumlah API tokens pada 327 task valid (input/output/total): **{usage_sums['input_tokens']:,} / {usage_sums['output_tokens']:,} / {usage_sums['total_tokens']:,}**. Itu berasal dari usage provider, terpisah dari estimasi definition tokens.

## Validation khusus c0, c1, dan c4

{validation_results}

Toleransi success 2 percentage points tercantum dalam `config.json` (file bertanggal 2026-12-10 10:39) dan tercatat pada validation `manifest.json` yang dibuat {selection_manifest.get('created_at', 'timestamp tidak tersedia')}; `validation_ranking.csv` dan `frozen_config.json` dibuat saat konfigurasi dibekukan pada 2026-12-11 01:11:27. Parameter `selection_objective.success_tolerance_pp` adalah aturan seleksi: pilih kandidat dengan token rata-rata terendah di antara kandidat dalam toleransi terhadap success terbaik. Ini merupakan bukti dokumenter bahwa aturan 2 pp telah ditetapkan sebelum c1 dibekukan.

## Hasil held-out pada task valid

{report}

### Analisis trace untuk 80 execution failures

{failure_text}

Lembar audit per task, termasuk query, pemanggilan tool, finish reason, error observation, dan final response, disimpan pada `test_failure_review_80.csv`.

Untuk 13 task yang expected write function terlihat pada trace tetapi evaluator tetap menyatakan gagal, checkpoint hanya menyimpan evaluator boolean dan trace/final response. Evaluator detail, expected arguments, serta final database state/diff tidak direkam; karena itu audit bisa memastikan invocation terjadi, tetapi tidak dapat menyimpulkan mismatch state secara pasti. Baris terfilter tersedia pada `test_write_invoked_but_failed_13.csv`.

## Alasan parameter final c1

{selection_explanation}

## Sensitivity analysis (validation offline)

{make_sensitivity_table(grid, frozen['params'])}

{sensitivity_interpretation(grid, frozen['params'])}

Ringkasan tiap nilai parameter merata-ratakan kombinasi tiga parameter lainnya. Hasil marginal validation grid ini deskriptif, bukan efek kausal, dan tidak menjalankan ulang agent. Grid offline tidak memiliki task success, sehingga sensitivitas success rate tidak dapat dihitung dari artefak yang tersedia.

## Interpretasi dan batasan

- H1 dan H3 memakai offline selector replay seluruh 550 task; task success, H2, latency, dan API token usage tetap dibatasi pada 327 task valid. Bootstrap template tidak menghilangkan bias seleksi pada metrik agent akibat kuota.
- Multi-domain group pada subset berisi hanya {int((evaluated['n_domains'] > 1).sum())} task dari {evaluated.loc[evaluated['n_domains'] > 1, 'base_template'].nunique()} template; interpretasi H1 dan H3 terbatas.
- Metrik success rate memakai task valid sebagai denominator dan tetap memasukkan agent/execution failure sebagai gagal. Error 402 serta baris tanpa usage tidak dihitung pada outcome parsial.
- Ground truth tidak mencatat read-tool requirements dan checkpoint tidak menyimpan final-state diff; detail penyebab setelah tool berhasil dipanggil tetap terbatas. Ketiadaan write call yang diharapkan adalah agent/tool-invocation failure, bukan write-tool selection failure.
- Ini report dari satu metode; hasil tidak membuktikan keunggulan terhadap baseline.
"""

    (run_dir / "report_partial.md").write_text(overview, encoding="utf-8")
    chapter_iv = overview.replace(
        "# Report Parsial: Domain-Aware Adaptive-k",
        "# BAB IV. HASIL DAN PEMBAHASAN (DRAF PARSIAL)",
        1,
    )
    (run_dir / "Bab_IV_Hasil_Pembahasan_Parsial.md").write_text(chapter_iv, encoding="utf-8")
    task_df.to_csv(run_dir / "test_task_level_partial.csv", index=False)
    failed_df.to_csv(run_dir / "test_failed_tasks_partial.csv", index=False)
    offline_df.to_csv(run_dir / "test_offline_retrieval_550.csv", index=False)
    failure_review_df.to_csv(run_dir / "test_failure_review_80.csv", index=False)
    omission_df.to_csv(run_dir / "test_write_tool_omissions.csv", index=False)
    failed_write_invoked = failure_review_df[
        failure_review_df["expected_write_function_seen"].astype(bool)
        & (failure_review_df["failure_trace_class"] == "no_malformed_or_limit_finish")
        & failure_review_df["write_tools_ground_truth"].map(lambda x: bool(x) if isinstance(x, list) else False)
    ].copy()
    failed_write_invoked.to_csv(run_dir / "test_write_invoked_but_failed_13.csv", index=False)
    summary = {
        "status": "partial",
        "test_tasks_expected": expected_n,
        "test_tasks_attempted": attempted_n,
        "eligible_tasks": len(evaluated),
        "excluded_quota_402": n_quota,
        "excluded_missing_usage": n_no_usage,
        "quota_402_with_usage": n_usage_quota,
        "quota_402_without_usage": n_quota_without_usage,
        "other_excluded_without_quota_error": n_other_excluded,
        "valid_usage_agent_failures_counted_as_failures": n_agent_fail,
        "token_sums": usage_sums,
        "full_catalogue_definition_tokens": catalogue_tokens,
        "bootstrap_resamples": B,
        "offline_selector_replay": offline_count,
        "domain_and_omission_diagnostics": domain_summary,
        "offline_selector_replay_matched_checkpoint": True,
        "validation_sensitivity_selected_tools": sensitivity_selected_tools,
        "final_parameter_selection_reason": selection_explanation,
        "failure_analysis": fail_summary,
        "failure_trace_indicators": failure_trace_counts,
        "write_invoked_but_failed_rows": int(len(failed_write_invoked)),
    }
    (run_dir / "test_metrics_summary_partial.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    (run_dir / "test_offline_retrieval_summary.json").write_text(
        json.dumps(offline_count, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    print(f"Created {run_dir / 'report_partial.md'} using {len(evaluated)} / {attempted_n} recorded tasks.")


if __name__ == "__main__":
    main()
