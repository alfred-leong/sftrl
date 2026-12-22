import json

import pytest

from src.cost_ledger import BudgetExceeded, CostLedger


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance(self, s):
        self.t += s


def make(tmp_path=None, budget=500.0, **kw):
    clock = FakeClock()
    led = CostLedger(budget, 4.0, 8, log_path=(tmp_path / "cost.jsonl") if tmp_path else None, clock=clock, **kw)
    return led, clock


def test_gpu_cost_from_training_time():
    led, clock = make()
    with led.training():
        clock.advance(3600)            # 1 h on 8 GPUs at $4 = $32
    assert led.gpu_hours == pytest.approx(8.0)
    assert led.cum_gpu_usd == pytest.approx(32.0)
    assert led.remaining() == pytest.approx(468.0)


def test_time_outside_training_is_free():
    led, clock = make()
    clock.advance(1000)                # idle before start
    with led.training():
        clock.advance(1800)
    clock.advance(5000)                # idle after stop
    assert led.cum_gpu_usd == pytest.approx(16.0)


def test_pause_inside_training_excludes_eval_and_ckpt():
    led, clock = make()
    with led.training():
        clock.advance(1800)
        with led.paused("eval"):
            clock.advance(3600)
        with led.paused("checkpoint"):
            clock.advance(900)
        clock.advance(1800)
    assert led.cum_gpu_usd == pytest.approx(32.0)
    assert led.paused_gpu_hours("eval") == pytest.approx(8.0)
    assert led.paused_gpu_hours("checkpoint") == pytest.approx(2.0)
    assert led.running is False


def test_live_cost_while_running():
    led, clock = make()
    led.start()
    clock.advance(450)
    assert led.cum_gpu_usd == pytest.approx(4.0)   # read mid-interval
    led.stop()


def test_trace_cost_formula_and_kept_fraction():
    led, _ = make()
    assert led.trace_cost(10_000_000, 2.0, 1.0) == pytest.approx(20.0)
    assert led.trace_cost(10_000_000, 2.0, 0.5) == pytest.approx(40.0)
    led.charge_traces(10_000_000, 12.0, 0.5, n_traces=2500)
    assert led.cum_trace_usd == pytest.approx(240.0)
    assert led.n_traces == 2500
    with pytest.raises(ValueError):
        led.trace_cost(1, 1.0, 0.0)


def test_trace_purchase_over_budget_raises():
    led, _ = make(budget=100.0)
    with pytest.raises(BudgetExceeded):
        led.charge_traces(10_000_000, 30.0, 1.0)     # $300
    assert led.cum_trace_usd == 0.0


def test_hard_stop_loop_never_exceeds_budget():
    led, clock = make(budget=10.0)
    steps = 0
    while led.can_afford(led.next_unit_estimate(default=0.5)):
        with led.training():
            clock.advance(60 + 7 * (steps % 3))   # ~$0.53-0.62 per step, varying
        led.end_unit(steps)
        steps += 1
    assert led.cum_total_usd <= 10.0
    assert led.remaining() < 0.62 + 1e-9          # stopped only when the next step might not fit
    assert steps == 16


def test_next_unit_estimate_is_max_of_window():
    led, clock = make(window=3)
    for s in (60, 120, 30, 30):
        with led.training():
            clock.advance(s)
        led.end_unit(0)
    # window holds the last 3 units (120, 30, 30 s) -> max 120 s = $1.0667
    assert led.next_unit_estimate() == pytest.approx(led.gpu_usd_for_seconds(120))


def test_milestones():
    led, clock = make()
    done = set()
    with led.training():
        clock.advance(3600 * 4)                  # $128
    assert led.crossed([100, 200, 300], done) == [100]
    assert led.crossed([100, 200, 300], done) == []
    with led.training():
        clock.advance(3600 * 6)                  # $320
    assert led.crossed([100, 200, 300], done) == [200, 300]


def test_jsonl_log_fields(tmp_path):
    led, clock = make(tmp_path)
    led.charge_traces(1_000_000, 2.0, 1.0)
    with led.training():
        clock.advance(36)
    led.end_unit(1, loss=0.5)
    rows = [json.loads(l) for l in (tmp_path / "cost.jsonl").read_text().splitlines()]
    assert len(rows) == 2
    for k in ("timestamp", "step", "cum_trace_usd", "cum_gpu_usd", "cum_total_usd", "gpu_hours"):
        assert k in rows[-1]
    assert rows[-1]["step"] == 1 and rows[-1]["loss"] == 0.5
    assert rows[-1]["cum_total_usd"] == pytest.approx(2.0 + 0.32)


def test_state_roundtrip_resume():
    led, clock = make()
    led.charge_traces(5_000_000, 2.0, 1.0)
    with led.training():
        clock.advance(3600)
    with led.paused("eval"):
        clock.advance(100)
    s = json.loads(json.dumps(led.state_dict()))
    led2, clock2 = make()
    led2.load_state_dict(s)
    assert led2.cum_total_usd == pytest.approx(led.cum_total_usd)
    with led2.training():
        clock2.advance(3600)
    assert led2.cum_gpu_usd == pytest.approx(64.0)
    assert led2.paused_seconds["eval"] == pytest.approx(100)


def test_from_config():
    cfg = {"cost": {"budget_usd": 5.0, "c_gpu_usd_per_gpu_hour": 4.0, "num_gpus": 8}}
    led = CostLedger.from_config(cfg)
    assert led.budget == 5.0 and led.num_gpus == 8


def test_prior_spend_counts_toward_budget_and_milestones():
    led, clock = make(budget=500.0)
    led.set_prior(400.0)                         # e.g. the SFT stage of a mixed allocation
    assert led.cum_total_usd == pytest.approx(400.0) and led.remaining() == pytest.approx(100.0)
    assert led.cum_gpu_usd == 0.0 and led.cum_trace_usd == 0.0
    done = {m for m in (50, 100, 400, 450, 500) if led.cum_total_usd >= m}
    with led.training():
        clock.advance(3600 * 2)                  # $64 of GRPO
    assert led.crossed([50, 100, 400, 450, 500], done) == [450]
    s = json.loads(json.dumps(led.state_dict()))
    led2, _ = make(budget=500.0)
    led2.load_state_dict(s)
    assert led2.prior_usd == 400.0 and led2.cum_total_usd == pytest.approx(464.0)
    assert led2.summary()["prior_usd"] == 400.0
