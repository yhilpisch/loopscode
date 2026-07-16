"""The AI Engineering Stack.
Chapter 31 - Deployment and Operations.

Implements a local-first operations playbook for the capstone
trading-signal system. The playbook covers local schedulers,
environment management, secrets handling, logs and traces,
backups, recovery, dashboards, alerts, persistent storage,
containers, and managed schedulers, all without changing the
local-first operating model the capstone has maintained since
Chapter 25.

The module provides concrete, runnable components:

* ``LocalScheduler`` --- a cron-like local scheduler that drives
  the loop on a declared cadence with jitter, missed-run handling,
  and a clean stop condition.
* ``EnvironmentManager`` --- records and validates the Python
  environment, dependency manifest, and configuration profile so
  deployments are reproducible.
* ``SecretsPolicy`` --- declares where secrets live, how they are
  loaded, and what may never be logged or committed.
* ``OperationsLogger`` --- structured run logging that can append
  JSON Lines when persistence is explicitly enabled.
* ``BackupManager`` --- snapshots persistent state, audit trails,
  and logs to a versioned backup directory with retention.
* ``RecoveryProcedure`` --- detects a crashed or interrupted run,
  produces a resume plan, and restores the last good state.
* ``DashboardSnapshot`` --- renders a read-only operational summary
  from the persistent state and the operations log.
* ``AlertRouter`` --- produces a severity-based delivery plan. The
  offline sketch does not send console, file, or webhook messages.
* ``HealthCheck`` --- a pre-flight check that verifies secrets,
  state file, disk space, and dependency manifest before a run.
* ``ContainerSpec`` --- emits a minimal container definition that
  packages the capstone for portable local or cloud execution.
* ``ManagedSchedulerSpec`` --- emits a cron or systemd timer
  specification for managed scheduling without a long-running
  daemon.

The script runs offline and deterministically by default. It does
not call the OANDA API, the OpenAI API, or any network service.
Run from the project root:

    python code/chapters/ch31_operations_playbook.py

The companion pytest module lives at
``code/chapters/test_ch31_operations_playbook.py``.

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any

# ------------------------------------------------------------------
# Module-level parameters
# ------------------------------------------------------------------
DEFAULT_CADENCE_SECONDS = 3600  # one hour between cycles
DEFAULT_JITTER_SECONDS = 120  # early scheduling tolerance, not randomness
MISSED_RUN_THRESHOLD = 2  # skip catch-up after this many missed runs
STATE_FILE = "loop_state.json"  # persistent state file name
BACKUP_DIR = "backups"  # backup directory name
LOG_FILE = "operations.log"  # JSON-lines operations log
ENV_MANIFEST = "requirements.ops.txt"  # operational dependency manifest
ENV_PROFILE = "ops"  # environment profile name
RETENTION_COUNT = 10  # number of backups to retain
MIN_DISK_MB = 100  # minimum free disk megabytes for a run
SECRETS_REDACTED = "***REDACTED***"  # placeholder for logged secrets

# Alert severity levels (mirrors Chapter 29)
ALERT_INFO = "info"
ALERT_WARNING = "warning"
ALERT_CRITICAL = "critical"

# Optional capabilities declare their own secret requirements. The
# default synthetic path requires none.
SECRET_KEYS = ("OPENAI_API_KEY", "OANDA_API_TOKEN")
NEVER_LOG_KEYS = frozenset(SECRET_KEYS)
NEVER_COMMIT_PATTERNS = ("oanda.cfg", ".env", "loop_state.json")
SENSITIVE_KEY_PARTS = ("api_key", "token", "secret", "authorization")


# ------------------------------------------------------------------
# Local scheduler
# ------------------------------------------------------------------
@dataclass
class LocalScheduler:
    """Local cadence decision helper with an early tolerance window.

    The scheduler decides when the loop should run and when it should
    stop. It does not itself execute the loop; it produces a
    ``ScheduleDecision`` the operator's runner consumes.
    """

    cadence_seconds: int = DEFAULT_CADENCE_SECONDS
    jitter_seconds: int = DEFAULT_JITTER_SECONDS
    missed_run_threshold: int = MISSED_RUN_THRESHOLD
    last_run_ts: float = 0.0
    circuit_breaker_tripped: bool = False
    cycle_count: int = 0
    max_cycles: int = 0  # 0 means unlimited

    def __post_init__(self) -> None:
        if self.cadence_seconds <= 0:
            raise ValueError("cadence_seconds must be positive")
        if not 0 <= self.jitter_seconds < self.cadence_seconds:
            raise ValueError("jitter_seconds must be within one cadence")

    def should_run(self, now: float) -> "ScheduleDecision":
        """Return a schedule decision for the current time."""
        if self.circuit_breaker_tripped:
            return ScheduleDecision(
                action="stop",
                reason="circuit breaker tripped",
                wait_seconds=0,
            )
        if self.max_cycles > 0 and self.cycle_count >= self.max_cycles:
            return ScheduleDecision(
                action="stop",
                reason="max cycles reached",
                wait_seconds=0,
            )
        elapsed = now - self.last_run_ts
        if elapsed < self.cadence_seconds - self.jitter_seconds:
            return ScheduleDecision(
                action="wait",
                reason="cadence not elapsed",
                wait_seconds=(
                    self.cadence_seconds - self.jitter_seconds - elapsed
                ),
            )
        missed = self._missed_runs(elapsed)
        if missed > self.missed_run_threshold:
            return ScheduleDecision(
                action="skip_catchup",
                reason=f"too many missed runs: {missed}",
                wait_seconds=0,
            )
        return ScheduleDecision(
            action="run",
            reason="cadence elapsed",
            wait_seconds=0,
        )

    def mark_run(self, now: float) -> None:
        """Record that a run started at the given time."""
        self.last_run_ts = now
        self.cycle_count += 1

    def acknowledge_skip(self, now: float) -> None:
        """Advance the schedule after deliberately skipping catch-up."""
        self.last_run_ts = now

    def trip_breaker(self) -> None:
        """Trip the circuit breaker so the scheduler stops."""
        self.circuit_breaker_tripped = True

    def reset_breaker(self) -> None:
        """Reset the circuit breaker after operator review."""
        self.circuit_breaker_tripped = False

    def _missed_runs(self, elapsed: float) -> int:
        """Estimate how many scheduled runs were missed."""
        return max(0, int(elapsed // self.cadence_seconds) - 1)


@dataclass
class ScheduleDecision:
    """The scheduler's verdict for the current time."""

    action: str  # run, wait, stop, skip_catchup
    reason: str
    wait_seconds: float


# ------------------------------------------------------------------
# Environment management
# ------------------------------------------------------------------
@dataclass
class EnvironmentManager:
    """Records and validates the runtime environment.

    The manager captures the Python version, the dependency manifest
    path, the active profile, and the working directory so a
    deployment is reproducible. It does not install packages; it
    checks that the manifest exists and the profile is declared.
    """

    python_version: str = ""
    manifest_path: str = ENV_MANIFEST
    profile: str = ENV_PROFILE
    working_dir: str = "."
    declared_profiles: tuple[str, ...] = ("ops", "dev", "ci")

    def capture(self) -> dict[str, str]:
        """Return a snapshot of the current environment metadata."""
        import sys  # local import so the module is self-contained

        return {
            "python_version": self.python_version or sys.version.split()[0],
            "manifest_path": self.manifest_path,
            "profile": self.profile,
            "working_dir": os.path.abspath(self.working_dir),
        }

    def validate(self) -> list[str]:
        """Return a list of validation errors (empty means valid)."""
        errors: list[str] = []
        if self.profile not in self.declared_profiles:
            errors.append(
                f"unknown profile: {self.profile}; "
                f"expected one of {', '.join(self.declared_profiles)}"
            )
        manifest_full = os.path.join(self.working_dir, self.manifest_path)
        if not os.path.exists(manifest_full):
            errors.append(f"manifest not found: {self.manifest_path}")
        return errors


# ------------------------------------------------------------------
# Secrets policy
# ------------------------------------------------------------------
@dataclass
class SecretsPolicy:
    """Declares how secrets are loaded and what must never be logged.

    The policy reads secrets from a local file or environment
    variables. It never prints secret values and it checks that
    known secret-bearing files are not tracked by version control.
    """

    source: str = "env"  # env, file, vault
    file_path: str = "oanda.cfg"
    required_keys: tuple[str, ...] = ()
    redacted: str = SECRETS_REDACTED

    def load_status(self) -> dict[str, bool]:
        """Return which required secret keys are present (not values)."""
        if self.source == "env":
            return {k: bool(os.environ.get(k)) for k in self.required_keys}
        if self.source == "file":
            if not os.path.exists(self.file_path):
                return {key: False for key in self.required_keys}
            with open(self.file_path, encoding="utf-8") as handle:
                declared = {
                    line.split("=", 1)[0].strip()
                    for line in handle
                    if "=" in line and not line.lstrip().startswith("#")
                }
            return {key: key in declared for key in self.required_keys}
        return {k: False for k in self.required_keys}

    def redact(self, record: dict[str, Any]) -> dict[str, Any]:
        """Return a copy of record with secret values redacted."""
        return {
            key: self._redact_value(key, value)
            for key, value in record.items()
        }

    def _redact_value(self, key: str, value: Any) -> Any:
        normalized = key.lower()
        if key in self.NEVER_LOG or any(
            part in normalized for part in SENSITIVE_KEY_PARTS
        ):
            return self.redacted
        if isinstance(value, dict):
            return self.redact(value)
        if isinstance(value, list):
            return [
                self._redact_value("", item)
                if not isinstance(item, dict)
                else self.redact(item)
                for item in value
            ]
        return value

    def check_untracked(self, tracked_files: list[str]) -> list[str]:
        """Return secret-bearing files that are wrongly tracked."""
        problems: list[str] = []
        for pattern in NEVER_COMMIT_PATTERNS:
            for tracked in tracked_files:
                if tracked.endswith(pattern):
                    problems.append(tracked)
        return problems

    NEVER_LOG = NEVER_LOG_KEYS


# ------------------------------------------------------------------
# Operations logger (structured JSON-lines)
# ------------------------------------------------------------------
@dataclass
class OperationsLogger:
    """Writes structured JSON-lines records for operational events.

    The logger appends one JSON object per line to the log file so
    downstream tools can parse the log with standard JSON parsers.
    It never writes secret values because the secrets policy redacts
    records before they reach the logger.
    """

    log_path: str = LOG_FILE
    persist: bool = False
    secrets: SecretsPolicy = field(default_factory=SecretsPolicy)
    _records: list[dict[str, Any]] = field(default_factory=list)

    def log(
        self,
        event: str,
        cycle: int = 0,
        level: str = "info",
        **fields: Any,
    ) -> dict[str, Any]:
        """Write one structured record and return the redacted copy."""
        record: dict[str, Any] = {
            "ts": time.time(),
            "event": event,
            "cycle": cycle,
            "level": level,
        }
        record.update(fields)
        clean = self.secrets.redact(record)
        self._records.append(clean)
        if self.persist:
            with open(self.log_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(clean, sort_keys=True) + "\n")
        return clean

    def records(self) -> list[dict[str, Any]]:
        """Return all records written so far (for testing)."""
        return list(self._records)

    def filter_by_event(self, event: str) -> list[dict[str, Any]]:
        """Return records matching an event name."""
        return [r for r in self._records if r.get("event") == event]


# ------------------------------------------------------------------
# Backup manager
# ------------------------------------------------------------------
@dataclass
class BackupManager:
    """Snapshots persistent state, audit trails, and logs.

    The manager copies declared files into a versioned backup
    directory and retains only the most recent ``retention_count``
    snapshots. Backups are the first line of recovery after a
    corrupted state file or a bad adaptation batch.
    """

    backup_dir: str = BACKUP_DIR
    retention: int = RETENTION_COUNT
    files: tuple[str, ...] = (STATE_FILE, LOG_FILE, "audit_trail.json")
    _snapshots: list[str] = field(default_factory=list)

    def snapshot(self, base_dir: str = ".") -> str:
        """Create a checksummed local snapshot and return its directory."""
        stamp = time.strftime("%Y%m%d-%H%M%S")
        dest = os.path.join(
            base_dir, self.backup_dir, f"{stamp}-{time.time_ns()}"
        )
        os.makedirs(dest, exist_ok=True)
        manifest: dict[str, str] = {}
        for name in self.files:
            src = os.path.join(base_dir, name)
            if os.path.exists(src):
                target = os.path.join(dest, os.path.basename(name))
                shutil.copy2(src, target)
                with open(target, "rb") as handle:
                    manifest[os.path.basename(name)] = hashlib.sha256(
                        handle.read()
                    ).hexdigest()
        with open(
            os.path.join(dest, "manifest.json"), "w", encoding="utf-8"
        ) as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True)
        self._snapshots.append(dest)
        self._enforce_retention(base_dir)
        return dest

    def _discover(self, base_dir: str = ".") -> list[str]:
        root = os.path.join(base_dir, self.backup_dir)
        if not os.path.isdir(root):
            return []
        return sorted(
            os.path.join(root, name)
            for name in os.listdir(root)
            if os.path.isdir(os.path.join(root, name))
        )

    def _enforce_retention(self, base_dir: str = ".") -> None:
        """Remove the oldest snapshots beyond the retention count."""
        snapshots = self._discover(base_dir)
        if len(snapshots) <= self.retention:
            self._snapshots = snapshots
            return
        excess = snapshots[: len(snapshots) - self.retention]
        for old in excess:
            shutil.rmtree(old)
        self._snapshots = snapshots[len(excess):]

    def latest(self, base_dir: str = ".") -> str | None:
        """Return the most recent snapshot directory or None."""
        snapshots = self._discover(base_dir) or self._snapshots
        if not snapshots:
            return None
        return snapshots[-1]

    def list_snapshots(self, base_dir: str = ".") -> list[str]:
        """Return all retained snapshot directories."""
        return self._discover(base_dir) or list(self._snapshots)


# ------------------------------------------------------------------
# Recovery procedure
# ------------------------------------------------------------------
@dataclass
class RecoveryProcedure:
    """Detects a crashed run and produces a resume plan.

    The procedure reads the persistent state file and the operations
    log to decide whether the last run completed or was interrupted.
    A completed run produces a ``resume`` plan; an interrupted run
    produces a ``recover`` plan that restores from the latest backup
    if the state file is corrupt.
    """

    state_path: str = STATE_FILE
    log_path: str = LOG_FILE
    backup: BackupManager = field(default_factory=BackupManager)

    def assess(self, base_dir: str = ".") -> dict[str, Any]:
        """Return a resume plan based on the current state."""
        state_full = os.path.join(base_dir, self.state_path)
        if not os.path.exists(state_full):
            return {
                "action": "cold_start",
                "reason": "no state file",
                "restore_from": None,
            }
        try:
            with open(state_full) as fh:
                raw = fh.read()
            state = json.loads(raw)
        except (json.JSONDecodeError, OSError):
            latest = self.backup.latest(base_dir)
            return {
                "action": "recover",
                "reason": "state file corrupt",
                "restore_from": latest,
            }
        cycles = state.get("cycles", [])
        if not isinstance(cycles, list) or not cycles:
            return {
                "action": "cold_start",
                "reason": "state contains no cycle records",
                "restore_from": None,
            }
        last = cycles[-1]
        last_cycle = int(last.get("cycle", 0))
        last_phase = str(last.get("phase", "unknown")).lower()
        if last_phase == "done":
            return {
                "action": "resume",
                "reason": "last cycle completed",
                "next_cycle": last_cycle + 1,
                "restore_from": None,
            }
        return {
            "action": "recover",
            "reason": f"last cycle interrupted at {last_phase}",
            "next_cycle": last_cycle,
            "restore_from": self.backup.latest(base_dir),
        }

    def restore(self, snapshot_dir: str, base_dir: str = ".") -> bool:
        """Restore the state file from a snapshot directory."""
        src = os.path.join(snapshot_dir, os.path.basename(self.state_path))
        if not os.path.exists(src):
            return False
        dest = os.path.join(base_dir, self.state_path)
        manifest_path = os.path.join(snapshot_dir, "manifest.json")
        if not os.path.exists(manifest_path):
            return False
        with open(manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
        with open(src, "rb") as handle:
            data = handle.read()
        expected = manifest.get(os.path.basename(self.state_path))
        if expected != hashlib.sha256(data).hexdigest():
            return False
        json.loads(data.decode("utf-8"))
        temporary = f"{dest}.restore"
        with open(temporary, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, dest)
        return True


# ------------------------------------------------------------------
# Dashboard snapshot (read-only)
# ------------------------------------------------------------------
@dataclass
class DashboardSnapshot:
    """Renders a read-only operational summary.

    The dashboard reads the persistent state and the operations log
    and returns a dictionary the operator inspects. It never writes
    to the state, never approves trades, and never adjusts
    parameters. The dashboard asks what the loop is doing; it does
    not act.
    """

    state_path: str = STATE_FILE
    log_path: str = LOG_FILE

    def render(self, base_dir: str = ".") -> dict[str, Any]:
        """Return a read-only summary of the current operational state."""
        state_full = os.path.join(base_dir, self.state_path)
        summary: dict[str, Any] = {
            "state_found": os.path.exists(state_full),
            "cycle_count": 0,
            "last_phase": "unknown",
            "alerts": [],
            "pending_candidates": 0,
        }
        if os.path.exists(state_full):
            try:
                with open(state_full) as fh:
                    state = json.loads(fh.read())
                cycles = state.get("cycles", [])
                summary["cycle_count"] = len(cycles)
                summary["last_phase"] = (
                    cycles[-1].get("phase", "unknown") if cycles else "unknown"
                )
                summary["alerts"] = state.get("alerts", [])[-5:]
                summary["pending_candidates"] = sum(
                    1
                    for item in state.get("candidates", [])
                    if item.get("status") == "pending_external_review"
                )
            except (json.JSONDecodeError, OSError):
                summary["last_phase"] = "corrupt"
        return summary


# ------------------------------------------------------------------
# Alert router
# ------------------------------------------------------------------
@dataclass
class AlertRouter:
    """Builds a delivery plan by severity without acting.

    The returned ``channels`` list is routing metadata for a future
    delivery adapter. This offline class records the plan but does not
    perform console, file, or webhook I/O.
    """

    logger: OperationsLogger = field(default_factory=OperationsLogger)
    webhook_url: str = ""  # empty means no webhook configured

    def route(
        self,
        severity: str,
        message: str,
        cycle: int = 0,
    ) -> dict[str, Any]:
        """Route one alert and return the delivery record."""
        channels: list[str] = []
        if severity == ALERT_CRITICAL:
            channels.append("console")
            if self.webhook_url:
                channels.append("webhook")
        elif severity == ALERT_WARNING:
            channels.append("console")
            channels.append("log")
        else:
            channels.append("log")
        record = self.logger.log(
            "alert",
            cycle=cycle,
            level=severity,
            message=message,
            channels=channels,
        )
        return record


# ------------------------------------------------------------------
# Health check (pre-flight)
# ------------------------------------------------------------------
@dataclass
class HealthCheck:
    """Pre-flight check that runs before the loop starts.

    The health check verifies that secrets are present, the state
    file is readable, the disk has enough free space, and the
    dependency manifest exists. A failed health check stops the
    loop before it can produce a half-run.
    """

    secrets: SecretsPolicy = field(default_factory=SecretsPolicy)
    env: EnvironmentManager = field(default_factory=EnvironmentManager)
    state_path: str = STATE_FILE
    min_disk_mb: int = MIN_DISK_MB

    def run(self, base_dir: str = ".") -> dict[str, Any]:
        """Return a health report with a boolean ``ok`` field."""
        problems: list[str] = []
        secret_status = self.secrets.load_status()
        missing = [k for k, present in secret_status.items() if not present]
        if missing:
            problems.append(f"missing secrets: {', '.join(missing)}")
        env_errors = self.env.validate()
        problems.extend(env_errors)
        state_full = os.path.join(base_dir, self.state_path)
        if os.path.exists(state_full):
            try:
                with open(state_full) as fh:
                    json.loads(fh.read())
            except (json.JSONDecodeError, OSError):
                problems.append("state file present but unreadable")
        free_mb = self._free_disk_mb(base_dir)
        if free_mb < self.min_disk_mb:
            problems.append(
                f"low disk: {free_mb} MB free, "
                f"need at least {self.min_disk_mb} MB"
            )
        return {
            "ok": len(problems) == 0,
            "problems": problems,
            "secrets": secret_status,
            "free_disk_mb": free_mb,
        }

    @staticmethod
    def _free_disk_mb(path: str) -> int:
        """Return free disk space in megabytes."""
        return int(shutil.disk_usage(path).free / (1024 * 1024))


# ------------------------------------------------------------------
# Container spec (portable packaging)
# ------------------------------------------------------------------
@dataclass
class ContainerSpec:
    """Emits a minimal container definition for portable execution.

    The spec does not build or run a container. It produces a
    dictionary a Dockerfile or Podman file generator can consume,
    keeping the local-first model intact: the container runs the
    same local scheduler, the same secrets policy, and the same
    read-only dashboard, just in a portable filesystem boundary.
    """

    base_image: str = "python:3.12-slim"
    workdir: str = "/app"
    entrypoint: str = "python code/chapters/ch29_autonomous_loop.py"
    secrets_mount: str = "/run/secrets"
    state_volume: str = "/app/state"
    exposed_port: int = 0  # 0 means no port exposed (local-first)

    def render(self) -> dict[str, Any]:
        """Return the container specification as a dictionary."""
        return {
            "base_image": self.base_image,
            "workdir": self.workdir,
            "entrypoint": self.entrypoint,
            "secrets_mount": self.secrets_mount,
            "state_volume": self.state_volume,
            "exposed_port": self.exposed_port,
            "notes": (
                "The container runs the local scheduler with the "
                "same secrets policy and read-only dashboard as "
                "the bare-metal deployment. No port is exposed by "
                "default because the capstone is local-first."
            ),
        }


# ------------------------------------------------------------------
# Managed scheduler spec (cron / systemd)
# ------------------------------------------------------------------
@dataclass
class ManagedSchedulerSpec:
    """Emits a system-crontab line or systemd unit fragments.

    The spec produces a declaration an operator can install in
    crontab or as a systemd timer. It does not install itself and
    it does not run a long-running daemon. The managed scheduler
    invokes the loop on a cadence and exits, which keeps the
    operating model local-first even when scheduling is managed.
    """

    cadence: str = "hourly"  # hourly, daily, every_15m
    command: str = "python code/chapters/ch29_autonomous_loop.py"
    working_dir: str = "/app"
    user: str = "ops"

    def render_cron(self) -> str:
        """Return an ``/etc/crontab`` line, including its user field."""
        schedule = self._cron_field()
        return (
            f"{schedule} {self.user} cd {self.working_dir} && "
            f"{self.command}"
        )

    def render_systemd(self) -> str:
        """Return a systemd timer unit body for the declared cadence."""
        on_calendar = self._systemd_calendar()
        return (
            "[Unit]\n"
            f"Description=Capstone loop ({self.cadence})\n\n"
            "[Timer]\n"
            f"OnCalendar={on_calendar}\n"
            "Persistent=true\n\n"
            "[Install]\n"
            "WantedBy=timers.target\n"
        )

    def render_systemd_service(self) -> str:
        """Return the companion oneshot service unit body."""
        return (
            "[Unit]\n"
            "Description=Run the capstone analysis cycle\n\n"
            "[Service]\n"
            "Type=oneshot\n"
            f"User={self.user}\n"
            f"WorkingDirectory={self.working_dir}\n"
            f"ExecStart={self.command}\n"
        )

    def _cron_field(self) -> str:
        """Map the cadence name to a cron schedule field."""
        if self.cadence == "hourly":
            return "0 * * * *"
        if self.cadence == "daily":
            return "0 6 * * *"
        if self.cadence == "every_15m":
            return "*/15 * * * *"
        return "0 * * * *"

    def _systemd_calendar(self) -> str:
        """Map the cadence name to a systemd OnCalendar value."""
        if self.cadence == "hourly":
            return "hourly"
        if self.cadence == "daily":
            return "*-*-* 06:00:00"
        if self.cadence == "every_15m":
            return "*:0/15"
        return "hourly"


# ------------------------------------------------------------------
# Operations playbook (ties the components together)
# ------------------------------------------------------------------
@dataclass
class OperationsPlaybook:
    """The top-level operations playbook for the capstone.

    The playbook wires the scheduler, secrets, logger, backup,
    recovery, dashboard, alert router, and health check into one
    pre-flight plus run cycle. It is the concrete realization of
    the local-first operations model: every component runs on the
    operator's machine, stores artifacts on local disk, and
    surfaces results locally.
    """

    scheduler: LocalScheduler = field(default_factory=LocalScheduler)
    secrets: SecretsPolicy = field(default_factory=SecretsPolicy)
    logger: OperationsLogger = field(default_factory=OperationsLogger)
    backup: BackupManager = field(default_factory=BackupManager)
    recovery: RecoveryProcedure = field(default_factory=RecoveryProcedure)
    dashboard: DashboardSnapshot = field(default_factory=DashboardSnapshot)
    alerts: AlertRouter = field(default_factory=AlertRouter)
    health: HealthCheck = field(default_factory=HealthCheck)
    env: EnvironmentManager = field(default_factory=EnvironmentManager)
    _preflight_ok: bool | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        """Sync the health check's env and secrets with the playbook's."""
        self.health.env = self.env
        self.health.secrets = self.secrets
        self.logger.secrets = self.secrets
        self.recovery.backup = self.backup
        self.alerts.logger = self.logger

    def pre_flight(self, base_dir: str = ".") -> dict[str, Any]:
        """Run the health check and log the result."""
        report = self.health.run(base_dir)
        self._preflight_ok = bool(report["ok"])
        self.logger.log(
            "pre_flight",
            level="info" if report["ok"] else "critical",
            ok=report["ok"],
            problems=report["problems"],
        )
        if not report["ok"]:
            self.alerts.route(
                ALERT_CRITICAL,
                "pre-flight check failed: "
                + "; ".join(report["problems"]),
            )
        return report

    def begin_cycle(self, now: float, base_dir: str = ".") -> dict[str, Any]:
        """Assess readiness and return a cycle-start record."""
        if self._preflight_ok is not True:
            return {
                "run": False,
                "decision": "preflight_required",
            }
        decision = self.scheduler.should_run(now)
        self.logger.log(
            "schedule_decision",
            level="info",
            action=decision.action,
            reason=decision.reason,
        )
        if decision.action != "run":
            if decision.action == "skip_catchup":
                self.scheduler.acknowledge_skip(now)
            return {"run": False, "decision": decision.action}
        plan = self.recovery.assess(base_dir)
        self.logger.log(
            "recovery_assess",
            level="info",
            action=plan["action"],
            reason=plan["reason"],
        )
        if plan["action"] == "recover":
            return {
                "run": False,
                "decision": "recovery_required",
                "plan": plan,
            }
        self.scheduler.mark_run(now)
        return {"run": True, "decision": "run", "plan": plan}

    def end_cycle(
        self,
        cycle: int,
        phase: str,
        base_dir: str = ".",
    ) -> dict[str, Any]:
        """Snapshot the state, refresh the dashboard, and return summary."""
        snap = self.backup.snapshot(base_dir)
        dash = self.dashboard.render(base_dir)
        self.logger.log(
            "cycle_end",
            cycle=cycle,
            level="info",
            phase=phase,
            backup=snap,
            dashboard=dash,
        )
        return {"backup": snap, "dashboard": dash}


# ------------------------------------------------------------------
# Demo entry point
# ------------------------------------------------------------------
def main() -> None:
    """Run a deterministic offline demonstration of the playbook."""
    print("=== Chapter 31: Offline Operations Playbook Sketch ===")
    with tempfile.TemporaryDirectory() as workdir:
        manifest = os.path.join(workdir, ENV_MANIFEST)
        with open(manifest, "w", encoding="utf-8") as handle:
            handle.write("# reviewed dependency lock belongs here\n")
        logger = OperationsLogger(
            log_path=os.path.join(workdir, LOG_FILE),
            persist=True,
        )
        playbook = OperationsPlaybook(
            env=EnvironmentManager(working_dir=workdir),
            logger=logger,
        )
        playbook.scheduler.max_cycles = 1
        playbook.scheduler.jitter_seconds = 0
        now = 1_000_000.0
        playbook.scheduler.last_run_ts = now - DEFAULT_CADENCE_SECONDS
        health = playbook.pre_flight(workdir)
        print(f"pre-flight ok: {health['ok']}")
        start = playbook.begin_cycle(now, workdir)
        print(f"cycle decision: {start['decision']}")
        if start["run"]:
            state = {
                "schema_version": 2,
                "cycles": [
                    {
                        "cycle": 1,
                        "phase": "done",
                        "timestamp": "2027-01-16T12:00:00Z",
                        "instruments": 0,
                    }
                ],
                "candidates": [],
                "alerts": [],
                "last_cycle": 1,
                "consecutive_failures": 0,
            }
            with open(
                os.path.join(workdir, STATE_FILE), "w", encoding="utf-8"
            ) as handle:
                json.dump(state, handle)
            end = playbook.end_cycle(1, "done", workdir)
            print(f"backup created: {os.path.basename(end['backup'])}")
            print(f"dashboard phase: {end['dashboard']['last_phase']}")
        print(f"persisted log records: {len(playbook.logger.records())}")

    container = ContainerSpec()
    print("container declaration:", json.dumps(container.render(), sort_keys=True))
    scheduler = ManagedSchedulerSpec()
    print("system crontab line:", scheduler.render_cron())
    print("systemd timer and service fragments emitted")


if __name__ == "__main__":
    main()
