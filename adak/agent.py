"""Agent execution + state-based evaluation using WorkBench's OWN pipeline (2026 layout).

Uses src.evals.inference._run_single_task (agent loop, ReAct prompt, error handling, reset_state) and
src.evals.evaluation.is_correct / has_side_effects, so results are comparable to official WorkBench numbers.
Only the tool list is ours: S(q) from the Domain-Aware Adaptive-k selector.
"""
from __future__ import annotations
import contextlib, io, os, sys, time, re
from contextvars import ContextVar
from dataclasses import dataclass, field
import random


@dataclass
class RunRecord:
    predicted_calls: list = field(default_factory=list)
    input_tokens: int | None = 0          # from API `usage`; None if the API/SDK path did not expose it
    output_tokens: int | None = 0
    total_tokens: int | None = 0
    llm_calls: int = 0
    system_prompt_tokens: int | None = None   # cl100k_base count of the rendered system prompt (NOT API usage)
    latency: float = 0.0
    steps: int = 0
    success: bool = False
    side_effects: bool = False
    infra_error: str | None = None        # API failure / context window / evaluator error (NOT a task failure)
    agent_error: str | None = None        # e.g. iteration/time limit reached (counted as task failure)
    final_response: str | None = None     # truncated AgentResult text, for failure inspection
    finish_reasons: list = field(default_factory=list)   # per LLM call (e.g. stop / length / content_filter)
    reasoning_tokens: int | None = None   # hidden 'thinking' tokens if the API reports them
    attempts: int = 1                      # >1 only when an EMPTY model response was retried
    usage_per_call: list = field(default_factory=list)   # [[prompt_tokens, completion_tokens], ...] per LLM call
    trace: list = field(default_factory=list)            # WorkBench trace steps (truncated) for manual failure review


def classify_agent_error(err: str, stopped_message: str) -> tuple[str | None, str | None]:
    """Return (agent_error, infra_error). Do not hide agent/tool failures as API failures.

    The WorkBench runner returns a string for errors, losing exception type. Be
    conservative: only known provider/network issues are excluded from task outcomes.
    Everything else, including context overflow and invalid tool arguments, fails the task.
    """
    if not err:
        return None, None
    if err == stopped_message:
        return err, None
    lower = err.lower()
    if is_quota_or_rate_limit_error(lower):
        return None, err
    infra_patterns = (
        r"\b(?:500|502|503|504)\b",
        r"api.?connection", r"connection.?error", r"connect.?timeout", r"read.?timeout",
        r"timeout.?error", r"service.?unavailable", r"gateway.?timeout",
        r"temporary.?unavailable", r"connection.?reset", r"network.?error",
    )
    if any(re.search(pattern, lower) for pattern in infra_patterns):
        return None, err
    return err, None


def is_quota_or_rate_limit_error(err: str | None) -> bool:
    """Recognize provider quota failures that must not count as task outcomes.

    Gemini's depleted-prepayment response uses HTTP 402. Some older checkpoints
    store only the status code under ``agent_error``, so keep this helper
    provider-agnostic and usable by checkpoint recovery too.
    """
    if not err:
        return False
    lower = str(err).lower()
    return any(re.search(pattern, lower) for pattern in (
        r"\b(?:402|429)\b", r"payment required", r"rate.?limit", r"quota",
        r"resource_exhausted", r"prepayment.{0,40}(?:deplet|zero|exhaust)",
    ))


_ACTIVE_METER = ContextVar("adak_active_usage_meter", default=None)


class UsageMeter:
    """Counts actual provider API usage for the current agent invocation.

    The SDK patch is installed once, but reads an active context-local meter.
    Subsequent agent instances do not accidentally write to an older instance.
    """
    installed = False
    def __init__(self): self.reset()
    def reset(self):
        self.inp = self.out = self.calls = self.reasoning = 0
        self.missing = False
        self.finish = []
        self.per_call = []
    def install(self):
        if UsageMeter.installed:
            return
        try:
            from openai.resources.chat.completions import Completions
        except ImportError as exc:
            raise RuntimeError("OpenAI Python SDK missing; cannot measure real token usage") from exc
        orig = Completions.create
        def wrapped(inst, *a, **k):
            result = orig(inst, *a, **k)
            meter = _ACTIVE_METER.get()
            if meter is None:
                return result
            meter.calls += 1
            usage = getattr(result, "usage", None)
            if usage is None:
                meter.missing = True
            else:
                inp = getattr(usage, "prompt_tokens", None)
                out = getattr(usage, "completion_tokens", None)
                if inp is None or out is None:
                    meter.missing = True
                else:
                    meter.inp += int(inp)
                    meter.out += int(out)
                    meter.per_call.append([int(inp), int(out)])
                details = getattr(usage, "completion_tokens_details", None)
                meter.reasoning += (getattr(details, "reasoning_tokens", 0) or 0) if details else 0
            try:
                meter.finish.append(str(result.choices[0].finish_reason))
            except (AttributeError, IndexError, TypeError):
                pass
            return result
        Completions.create = wrapped
        UsageMeter.installed = True

    @contextlib.contextmanager
    def tracking(self):
        token = _ACTIVE_METER.set(self)
        try:
            yield
        finally:
            _ACTIVE_METER.reset(token)


@contextlib.contextmanager
def _in_dir(path):
    old = os.getcwd(); os.chdir(path)
    try: yield
    finally: os.chdir(old)


class RealAgent:
    """Runs WorkBench's agent with a restricted tool list."""
    def __init__(self, cfg: dict, tools_by_id: dict, repo: str):
        self.repo = os.path.abspath(repo)
        sys.path.insert(0, self.repo)
        try:
            from dotenv import load_dotenv
            load_dotenv(os.path.join(self.repo, ".env")); load_dotenv()
        except Exception:
            pass
        from src.evals.inference import _run_single_task, HARDCODED_CURRENT_TIME
        from src.evals.agent import MODEL_REGISTRY, build_system_prompt, AGENT_STOPPED_MESSAGE
        from src.evals.evaluation import is_correct, has_side_effects
        if cfg["model"] not in MODEL_REGISTRY:
            raise ValueError(f"agent.model '{cfg['model']}' not in MODEL_REGISTRY: {sorted(MODEL_REGISTRY)}")
        if cfg.get("omit_temperature", False):
            # WorkBench hard-codes temperature=0 in _run_single_task; Google recommends the default (1.0) for Gemini 3.
            # Marking the model as "temperature not supported" makes WorkBench omit the parameter (provider default).
            MODEL_REGISTRY[cfg["model"]] = MODEL_REGISTRY[cfg["model"]]._replace(supports_temperature=False)
            print(f"[agent] temperature omitted for {cfg['model']} (provider default); runs are NOT deterministic")
        self._run, self._build_prompt, self._stopped = _run_single_task, build_system_prompt, AGENT_STOPPED_MESSAGE
        self._is_correct, self._has_side_effects = is_correct, has_side_effects
        self.cfg, self.tools = cfg, tools_by_id
        t = HARDCODED_CURRENT_TIME      # identical to inference.generate_results
        self.prefix = (f"Today's date is {t.strftime('%A')}, {t.date()} and the current time is {t.time()}. "
                       f"Remember the current date and time when completing tasks. "
                       f"Meetings must not start before 9am or end after 6pm.")
        self.meter = UsageMeter(); self.meter.install()
        try:
            import tiktoken; self._enc = tiktoken.get_encoding("cl100k_base")
        except Exception:
            self._enc = None

    def run(self, task, tool_ids) -> RunRecord:
        if float(self.cfg.get("sleep_between_tasks", 0)) > 0:
            time.sleep(float(self.cfg["sleep_between_tasks"]))
        rec = RunRecord()
        t0 = time.perf_counter()
        objs = [self.tools[i].obj for i in tool_ids]
        if self._enc:
            if self.cfg.get("structured_outputs", False):      # native function calling: tools go in the `tools` parameter
                import json as _json
                from src.tools.tool import tool_to_openai_schema
                rec.system_prompt_tokens = len(self._enc.encode(_json.dumps([tool_to_openai_schema(o) for o in objs])))
            else:
                rec.system_prompt_tokens = len(self._enc.encode(self._build_prompt(objs, self.prefix, self.cfg.get("act_without_confirmation", False))))
        self.meter.reset()
        max_try = 1 + int(self.cfg.get("empty_retries", 2))
        with self.meter.tracking():
            for attempt in range(max_try):
                with _in_dir(self.repo), contextlib.redirect_stdout(io.StringIO()):
                    out = self._run(0, task.query, self.cfg["model"], objs, self.prefix,
                                    self.cfg.get("act_without_confirmation", False), self.cfg.get("structured_outputs", False))
                empty = (not out["function_calls"]) and not out["error"] and bool(out["trace"]) and \
                        all(not str(st.get("llm_output") or "").strip() for st in out["trace"])
                if not empty: break
        rec.attempts = attempt + 1
        rec.latency = time.perf_counter() - t0
        rec.predicted_calls, rec.steps = list(out["function_calls"]), len(out["trace"])
        err = out["error"] or ""
        rec.finish_reasons, rec.reasoning_tokens = list(self.meter.finish), (self.meter.reasoning or None)
        if empty and not err: err = "empty_llm_response"      # model returned nothing: not a task outcome
        rec.final_response = str(out.get("full_response", ""))[:600]
        rec.usage_per_call = [list(x) for x in self.meter.per_call]
        rec.trace = [{k: (v[:1500] if isinstance(v, str) else v) for k, v in dict(st).items()} for st in (out.get("trace") or [])]
        m = self.meter; rec.llm_calls = m.calls
        if m.calls == 0 or m.missing: rec.input_tokens = rec.output_tokens = rec.total_tokens = None
        else: rec.input_tokens, rec.output_tokens, rec.total_tokens = m.inp, m.out, m.inp + m.out
        rec.agent_error, rec.infra_error = classify_agent_error(err, self._stopped)
        if rec.infra_error:
            rec.infra_error = rec.infra_error[:300]
        if not rec.infra_error:
            try:
                with _in_dir(self.repo):
                    rec.success = bool(self._is_correct(rec.predicted_calls, task.gt_calls, err))
                    rec.side_effects = bool(self._has_side_effects(rec.predicted_calls, rec.success))
            except Exception as e:
                rec.infra_error = f"evaluator: {type(e).__name__}: {str(e)[:200]}"
        return rec


# ------------------------------------------------------------------ mock agent
class MockAgent:
    """SIMULATED agent for pipeline testing only. Outcomes are random draws and MUST NOT be reported."""
    def __init__(self, seed=0): self.rng = random.Random(seed)

    def run(self, task, tool_ids) -> RunRecord:
        have = set(tool_ids); need = set(task.write_tools)
        p = 0.85 if need <= have else 0.15
        n_in = 400 + 60 * len(tool_ids)
        return RunRecord(predicted_calls=[], input_tokens=n_in, output_tokens=80, total_tokens=n_in + 80,
                         latency=self.rng.uniform(1, 3), steps=2, success=self.rng.random() < p)
