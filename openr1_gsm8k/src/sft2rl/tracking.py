"""Local experiment tracking via trackio.

We drive trackio through our own TrainerCallback (rather than transformers'
report_to integration) so that every record passing through ``Trainer.log`` —
training loss, lr, per-source val loss, overall val loss, tokens_seen — is
forwarded with one consistent code path, independent of integration-name churn
across library versions. Logging happens on the main process only.
"""

from __future__ import annotations

import logging

from transformers import TrainerCallback

from .config import Config, dump_config

log = logging.getLogger(__name__)


def init_tracking(cfg: Config, seed: int, is_main: bool):
    if not (cfg.tracking.enabled and is_main):
        return None
    import trackio

    run_name = cfg.output.run_name or f"seed{seed}"
    trackio.init(
        project=cfg.tracking.project,
        name=run_name,
        config=dump_config(cfg),
    )
    log.info("trackio initialized: project=%s run=%s", cfg.tracking.project, run_name)
    return trackio


class TrackioCallback(TrainerCallback):
    """Forward every Trainer.log record to trackio (main process only)."""

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self._trackio = None
        if enabled:
            import trackio

            self._trackio = trackio

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not (self.enabled and state.is_world_process_zero and logs):
            return control
        values = {k: float(v) for k, v in logs.items()
                  if isinstance(v, (int, float))}
        if values:
            # A tracking error must never kill a multi-hour training run.
            try:
                self._trackio.log(values, step=state.global_step)
            except Exception as e:  # noqa: BLE001
                log.warning("trackio.log failed (continuing): %s", e)
        return control

    # NOTE: we intentionally do NOT finish trackio in on_train_end. main() runs a
    # final post-training evaluate() *after* trainer.train() returns, which logs
    # via on_log; finishing here would close the run and make that final log raise
    # "Call trackio.init() before trackio.log()". main() finishes explicitly at the
    # very end instead (see finish()).
    def finish(self):
        if self.enabled and self._trackio is not None:
            try:
                self._trackio.finish()
            except Exception as e:  # noqa: BLE001
                log.warning("trackio.finish failed: %s", e)
