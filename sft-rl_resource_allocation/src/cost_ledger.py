"""Dollar accounting for one experimental arm.

Charged to the budget:
  * trace cost   c_gen / 1e6 * trace_tokens / kept_fraction       (charge_traces)
  * GPU cost     c_gpu * num_gpus * wall_clock_hours of training   (the `training` timer)
Not charged (logged separately): evaluation and checkpoint saving (the `paused(kind)` timer).
Carried in (set_prior): spend of an earlier stage of the same $-budget (e.g. SFT before GRPO in a
mixed allocation). It counts toward cum_total_usd / remaining() / milestones but is not this run's
trace or GPU spend.

Typical loop:

    ledger = CostLedger.from_config(cost_cfg, "runs/x/cost.jsonl")
    ledger.charge_traces(tokens, c_gen, kept_fraction)          # SFT arms, once up front
    while True:
        if not ledger.can_afford(ledger.next_unit_estimate()):
            break                                               # hard stop, cleanly
        with ledger.training():
            train_step()
        ledger.end_unit(step)                                   # records unit cost + writes a JSONL row
        if want_eval:
            with ledger.paused("eval"):
                evaluate()

`next_unit_estimate()` is the largest of the last `window` unit costs (conservative), or an explicit
estimate passed by the caller (e.g. from throughput calibration before the first step).

The clock is injectable so tests can simulate time. State round-trips through state_dict() /
load_state_dict() so a resumed run continues the same ledger.
"""
from __future__ import annotations

import json
import time
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable


class BudgetExceeded(RuntimeError):
    pass


class CostLedger:
    def __init__(self, budget_usd: float, c_gpu_usd_per_gpu_hour: float, num_gpus: int,
                 log_path: str | Path | None = None, clock: Callable[[], float] = time.monotonic,
                 window: int = 5, meta: dict | None = None):
        self.budget = float(budget_usd)
        self.c_gpu = float(c_gpu_usd_per_gpu_hour)
        self.num_gpus = int(num_gpus)
        self.clock = clock
        self.log_path = Path(log_path) if log_path else None
        self.meta = meta or {}

        self.prior_usd = 0.0                   # carried-in spend of an earlier stage (set_prior)
        self.cum_trace_usd = 0.0
        self.trace_tokens = 0
        self.n_traces = 0
        self.train_seconds = 0.0
        self.paused_seconds: dict[str, float] = {}
        self._t0: float | None = None          # start of the current training interval
        self._unit_start_usd = 0.0
        self._unit_costs: deque[float] = deque(maxlen=window)

        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_config(cls, cost_cfg: dict, log_path=None, **kw) -> "CostLedger":
        c = cost_cfg.get("cost", cost_cfg)
        return cls(c["budget_usd"], c["c_gpu_usd_per_gpu_hour"], c["num_gpus"], log_path, **kw)

    # ------------------------------------------------------------------ totals
    def _live_train_seconds(self) -> float:
        extra = (self.clock() - self._t0) if self._t0 is not None else 0.0
        return self.train_seconds + extra

    @property
    def gpu_hours(self) -> float:
        return self._live_train_seconds() / 3600.0 * self.num_gpus

    @property
    def cum_gpu_usd(self) -> float:
        return self.gpu_hours * self.c_gpu

    @property
    def cum_total_usd(self) -> float:
        return self.prior_usd + self.cum_trace_usd + self.cum_gpu_usd

    def set_prior(self, usd: float):
        """Carry in the spend of an earlier stage that shares this budget (call once, before charging)."""
        self.prior_usd = float(usd)
        self._unit_start_usd = self.cum_total_usd
        self.log(step=None, event="prior_spend", prior_usd=self.prior_usd)

    def remaining(self) -> float:
        return self.budget - self.cum_total_usd

    def paused_gpu_hours(self, kind: str) -> float:
        return self.paused_seconds.get(kind, 0.0) / 3600.0 * self.num_gpus

    # ------------------------------------------------------------------ charging
    def trace_cost(self, trace_tokens: int, c_gen: float, kept_fraction: float) -> float:
        if not 0 < kept_fraction <= 1:
            raise ValueError("kept_fraction must be in (0, 1]")
        return c_gen / 1e6 * trace_tokens / kept_fraction

    def charge_traces(self, trace_tokens: int, c_gen: float, kept_fraction: float, n_traces: int = 0,
                      allow_overdraft: bool = False) -> float:
        usd = self.trace_cost(trace_tokens, c_gen, kept_fraction)
        if not allow_overdraft and usd > self.remaining() + 1e-9:
            raise BudgetExceeded(f"trace purchase ${usd:.2f} exceeds remaining ${self.remaining():.2f}")
        self.cum_trace_usd += usd
        self.trace_tokens += int(trace_tokens)
        self.n_traces += int(n_traces)
        self.log(step=None, event="charge_traces", trace_usd=usd, trace_tokens=int(trace_tokens),
                 n_traces=int(n_traces), c_gen=c_gen, kept_fraction=kept_fraction)
        return usd

    def gpu_usd_for_seconds(self, seconds: float) -> float:
        return seconds / 3600.0 * self.num_gpus * self.c_gpu

    # ------------------------------------------------------------------ timers
    def start(self, at: float | None = None):
        """Start charging. `at` back-dates the start (e.g. to process launch, so startup is charged)."""
        if self._t0 is None:
            self._t0 = self.clock() if at is None else at

    def stop(self):
        if self._t0 is not None:
            self.train_seconds += self.clock() - self._t0
            self._t0 = None

    @property
    def running(self) -> bool:
        return self._t0 is not None

    @contextmanager
    def training(self):
        """Charge the wall-clock of the enclosed block (nest-safe: an outer timer keeps running)."""
        was_running = self.running
        self.start()
        try:
            yield self
        finally:
            if not was_running:
                self.stop()

    @contextmanager
    def paused(self, kind: str = "eval"):
        """Do not charge the enclosed block; record its wall-clock under `kind` instead."""
        was_running = self.running
        self.stop()
        t = self.clock()
        try:
            yield self
        finally:
            self.paused_seconds[kind] = self.paused_seconds.get(kind, 0.0) + self.clock() - t
            if was_running:
                self.start()

    # ------------------------------------------------------------------ units of work / hard stop
    def begin_unit(self):
        self._unit_start_usd = self.cum_total_usd

    def end_unit(self, step: int, **extra) -> dict:
        """Close one unit of work (e.g. an optimizer step), remember its cost, write and return a log row."""
        usd = self.cum_total_usd - self._unit_start_usd
        self._unit_costs.append(usd)
        self._unit_start_usd = self.cum_total_usd
        return self.log(step=step, unit_usd=usd, **extra)

    def next_unit_estimate(self, default: float | None = None) -> float:
        if self._unit_costs:
            return max(self._unit_costs)
        if default is None:
            return 0.0
        return float(default)

    def can_afford(self, next_unit_usd: float) -> bool:
        return self.cum_total_usd + next_unit_usd <= self.budget + 1e-9

    def crossed(self, milestones_usd: list[float], done: set) -> list[float]:
        """Milestones (in $) reached since the last call; `done` is updated in place."""
        new = [m for m in milestones_usd if m not in done and self.cum_total_usd >= m]
        done.update(new)
        return new

    # ------------------------------------------------------------------ logging / state
    def row(self, step=None, **extra) -> dict:
        r = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "step": step,
            "prior_usd": round(self.prior_usd, 6),
            "cum_trace_usd": round(self.cum_trace_usd, 6),
            "cum_gpu_usd": round(self.cum_gpu_usd, 6),
            "cum_total_usd": round(self.cum_total_usd, 6),
            "gpu_hours": round(self.gpu_hours, 6),
            "remaining_usd": round(self.remaining(), 6),
            "eval_gpu_hours": round(self.paused_gpu_hours("eval"), 6),
            "ckpt_gpu_hours": round(self.paused_gpu_hours("checkpoint"), 6),
        }
        r.update(extra)
        return r

    def log(self, step=None, **extra) -> dict:
        r = self.row(step, **extra)
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(r) + "\n")
        return r

    def summary(self) -> dict:
        return {**self.meta, "budget_usd": self.budget, "prior_usd": self.prior_usd, "cum_trace_usd": self.cum_trace_usd,
                "cum_gpu_usd": self.cum_gpu_usd, "cum_total_usd": self.cum_total_usd,
                "unspent_usd": self.remaining(), "train_gpu_hours": self.gpu_hours,
                "paused_gpu_hours": {k: self.paused_gpu_hours(k) for k in self.paused_seconds},
                "n_traces": self.n_traces, "trace_tokens": self.trace_tokens}

    def state_dict(self) -> dict:
        return {"prior_usd": self.prior_usd, "cum_trace_usd": self.cum_trace_usd, "trace_tokens": self.trace_tokens,
                "n_traces": self.n_traces, "train_seconds": self._live_train_seconds(),
                "paused_seconds": dict(self.paused_seconds), "unit_costs": list(self._unit_costs)}

    def load_state_dict(self, s: dict):
        self.prior_usd = s.get("prior_usd", 0.0)
        self.cum_trace_usd = s["cum_trace_usd"]
        self.trace_tokens = s["trace_tokens"]
        self.n_traces = s["n_traces"]
        self.train_seconds = s["train_seconds"]
        self.paused_seconds = dict(s["paused_seconds"])
        self._unit_costs.clear()
        self._unit_costs.extend(s["unit_costs"])
        self._t0 = None
        self._unit_start_usd = self.cum_total_usd
