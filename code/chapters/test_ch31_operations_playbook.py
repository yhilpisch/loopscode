"""Regression tests for Chapter 31's offline operations playbook."""

from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from ch31_operations_playbook import (  # noqa: E402
    ALERT_CRITICAL,
    BackupManager,
    ContainerSpec,
    DashboardSnapshot,
    ENV_MANIFEST,
    EnvironmentManager,
    HealthCheck,
    LocalScheduler,
    ManagedSchedulerSpec,
    OperationsLogger,
    OperationsPlaybook,
    RecoveryProcedure,
    SECRETS_REDACTED,
    STATE_FILE,
    SecretsPolicy,
)
from ch31_practice_preflight import run_preflight  # noqa: E402
from oanda_practice import MockOandaPracticeClient  # noqa: E402


def _write_state(workdir, cycle: int = 1, phase: str = "done") -> str:
    path = os.path.join(workdir, STATE_FILE)
    data = {
        "schema_version": 2,
        "cycles": [
            {
                "cycle": cycle,
                "phase": phase,
                "timestamp": "2027-01-16T12:00:00Z",
                "instruments": 2,
            }
        ],
        "candidates": [
            {"status": "pending_external_review"},
            {"status": "closed"},
        ],
        "alerts": [],
        "last_cycle": cycle if phase == "done" else cycle - 1,
        "consecutive_failures": int(phase == "failed"),
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle)
    return path


def _write_manifest(workdir) -> None:
    with open(
        os.path.join(workdir, ENV_MANIFEST), "w", encoding="utf-8"
    ) as handle:
        handle.write("# lock file fixture\n")


def test_scheduler_waits_runs_and_stops() -> None:
    scheduler = LocalScheduler(cadence_seconds=100, jitter_seconds=0, max_cycles=1)
    scheduler.last_run_ts = 1000
    assert scheduler.should_run(1050).action == "wait"
    assert scheduler.should_run(1100).action == "run"
    scheduler.mark_run(1100)
    assert scheduler.should_run(1200).action == "stop"


def test_scheduler_acknowledges_skipped_catchup() -> None:
    scheduler = LocalScheduler(
        cadence_seconds=100,
        jitter_seconds=0,
        missed_run_threshold=1,
    )
    scheduler.last_run_ts = 1000
    assert scheduler.should_run(1500).action == "skip_catchup"
    scheduler.acknowledge_skip(1500)
    assert scheduler.should_run(1501).action == "wait"


def test_environment_validation_requires_manifest(tmp_path) -> None:
    env = EnvironmentManager(working_dir=str(tmp_path))
    assert env.validate()
    _write_manifest(str(tmp_path))
    assert env.validate() == []


def test_offline_secrets_policy_requires_no_credentials(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    policy = SecretsPolicy(required_keys=())
    assert policy.load_status() == {}


def test_recursive_redaction_catches_nested_tokens() -> None:
    policy = SecretsPolicy()
    clean = policy.redact(
        {
            "headers": {"Authorization": "Bearer secret"},
            "items": [{"api_token": "secret"}],
        }
    )
    assert clean["headers"]["Authorization"] == SECRETS_REDACTED
    assert clean["items"][0]["api_token"] == SECRETS_REDACTED


def test_logger_persists_valid_json_lines(tmp_path) -> None:
    path = tmp_path / "ops.jsonl"
    logger = OperationsLogger(log_path=str(path), persist=True)
    logger.log("cycle", api_token="secret")
    with open(path, encoding="utf-8") as handle:
        record = json.loads(handle.readline())
    assert record["api_token"] == SECRETS_REDACTED


def test_backup_writes_checksum_manifest(tmp_path) -> None:
    _write_state(str(tmp_path))
    manager = BackupManager(retention=2)
    snapshot = manager.snapshot(str(tmp_path))
    assert os.path.exists(os.path.join(snapshot, "manifest.json"))
    assert os.path.exists(os.path.join(snapshot, STATE_FILE))


def test_backup_retention_survives_directory_discovery(tmp_path) -> None:
    _write_state(str(tmp_path))
    manager = BackupManager(retention=2)
    manager.snapshot(str(tmp_path))
    manager.snapshot(str(tmp_path))
    manager.snapshot(str(tmp_path))
    assert len(manager.list_snapshots(str(tmp_path))) == 2


def test_recovery_reads_chapter_29_schema(tmp_path) -> None:
    _write_state(str(tmp_path), cycle=3, phase="done")
    plan = RecoveryProcedure().assess(str(tmp_path))
    assert plan["action"] == "resume"
    assert plan["next_cycle"] == 4


def test_recovery_requires_review_for_failed_cycle(tmp_path) -> None:
    _write_state(str(tmp_path), cycle=3, phase="failed")
    plan = RecoveryProcedure().assess(str(tmp_path))
    assert plan["action"] == "recover"
    assert plan["next_cycle"] == 3


def test_restore_verifies_checksum(tmp_path) -> None:
    _write_state(str(tmp_path), cycle=2)
    backup = BackupManager()
    snapshot = backup.snapshot(str(tmp_path))
    with open(os.path.join(snapshot, STATE_FILE), "a", encoding="utf-8") as handle:
        handle.write("tampered")
    assert RecoveryProcedure(backup=backup).restore(snapshot, str(tmp_path)) is False


def test_dashboard_uses_candidates_not_legacy_trades(tmp_path) -> None:
    _write_state(str(tmp_path), cycle=2)
    result = DashboardSnapshot().render(str(tmp_path))
    assert result["cycle_count"] == 1
    assert result["last_phase"] == "done"
    assert result["pending_candidates"] == 1


def test_health_check_passes_for_synthetic_profile(tmp_path) -> None:
    _write_manifest(str(tmp_path))
    health = HealthCheck(
        secrets=SecretsPolicy(required_keys=()),
        env=EnvironmentManager(working_dir=str(tmp_path)),
    )
    assert health.run(str(tmp_path))["ok"] is True


def test_playbook_blocks_cycle_before_preflight(tmp_path) -> None:
    playbook = OperationsPlaybook(
        env=EnvironmentManager(working_dir=str(tmp_path))
    )
    assert playbook.begin_cycle(1000, str(tmp_path))["decision"] == (
        "preflight_required"
    )


def test_playbook_runs_after_preflight(tmp_path) -> None:
    _write_manifest(str(tmp_path))
    playbook = OperationsPlaybook(
        env=EnvironmentManager(working_dir=str(tmp_path))
    )
    playbook.scheduler.cadence_seconds = 10
    playbook.scheduler.jitter_seconds = 0
    playbook.scheduler.last_run_ts = 90
    assert playbook.pre_flight(str(tmp_path))["ok"] is True
    result = playbook.begin_cycle(100, str(tmp_path))
    assert result["run"] is True


def test_playbook_does_not_auto_restore_interrupted_state(tmp_path) -> None:
    _write_manifest(str(tmp_path))
    _write_state(str(tmp_path), cycle=2, phase="failed")
    playbook = OperationsPlaybook(
        env=EnvironmentManager(working_dir=str(tmp_path))
    )
    playbook.scheduler.cadence_seconds = 10
    playbook.scheduler.jitter_seconds = 0
    playbook.scheduler.last_run_ts = 90
    playbook.pre_flight(str(tmp_path))
    result = playbook.begin_cycle(100, str(tmp_path))
    assert result["run"] is False
    assert result["decision"] == "recovery_required"


def test_alert_router_only_records_delivery_plan() -> None:
    playbook = OperationsPlaybook()
    record = playbook.alerts.route(ALERT_CRITICAL, "stop")
    assert "console" in record["channels"]
    assert playbook.logger.filter_by_event("alert")


def test_container_spec_is_a_declaration() -> None:
    spec = ContainerSpec().render()
    assert spec["exposed_port"] == 0
    assert spec["state_volume"] == "/app/state"


def test_managed_scheduler_emits_timer_and_service() -> None:
    spec = ManagedSchedulerSpec(cadence="hourly")
    assert "OnCalendar=hourly" in spec.render_systemd()
    assert "Type=oneshot" in spec.render_systemd_service()
    assert spec.render_cron().startswith("0 * * * *")


def test_practice_preflight_is_read_only() -> None:
    gateway = MockOandaPracticeClient()
    result = run_preflight(gateway)
    assert result["check"] == "read_only_practice_preflight"
    assert len(result["market_data"]["candles"]) == 3
    assert result["open_trades"]["trades"] == []
    assert gateway.open_trades()["trades"] == []
