"""Policy versioning (spec §2 ``tune``/``rollback``).

Every approved ``tune`` archives the current policy to
``policy_history/routing_policy.<timestamp>.yaml`` and bumps ``revision``.
``rollback`` restores the most recent archived revision. Tuning must feel
zero-risk, so writes are archive-first.
"""

from __future__ import annotations

import time
from pathlib import Path

import yaml

from .schema import RoutingPolicy

HISTORY_DIRNAME = "policy_history"


def history_dir(policy_path: Path) -> Path:
    return policy_path.parent / HISTORY_DIRNAME


def _timestamp() -> str:
    # UTC, filesystem-safe. gmtime avoids the banned argless datetime.now().
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def archive_current(policy_path: Path) -> Path | None:
    """Copy the live policy into the history dir. Returns the archive path, or
    None if there was nothing to archive."""
    if not policy_path.exists():
        return None
    hdir = history_dir(policy_path)
    hdir.mkdir(parents=True, exist_ok=True)
    dest = hdir / f"routing_policy.{_timestamp()}.yaml"
    # Guard against two saves within the same second.
    if dest.exists():
        dest = hdir / f"routing_policy.{_timestamp()}.{int(time.monotonic()*1000)%1000}.yaml"
    dest.write_text(policy_path.read_text(encoding="utf-8"), encoding="utf-8")
    return dest


def write_policy(policy: RoutingPolicy, policy_path: Path) -> None:
    policy_path.parent.mkdir(parents=True, exist_ok=True)
    data = policy.model_dump(mode="json", exclude_none=True)
    with policy_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, sort_keys=False, allow_unicode=True)


def list_archives(policy_path: Path) -> list[Path]:
    hdir = history_dir(policy_path)
    if not hdir.exists():
        return []
    return sorted(hdir.glob("routing_policy.*.yaml"))


def save_new_revision(new_policy: RoutingPolicy, policy_path: Path) -> Path | None:
    """Archive the current policy, then write ``new_policy`` with a bumped
    revision and a fresh ``compiled_at``. Returns the archive path."""
    archive = archive_current(policy_path)
    # Bump revision relative to whatever is currently on disk.
    current_rev = 0
    if policy_path.exists():
        try:
            current = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
            current_rev = int(current.get("revision", 0))
        except (yaml.YAMLError, ValueError, TypeError, AttributeError):
            current_rev = 0
    new_policy.revision = max(new_policy.revision, current_rev + 1)
    new_policy.compiled_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_policy(new_policy, policy_path)
    return archive


def rollback(policy_path: Path) -> Path:
    """Restore the most recent archived revision, archiving the current one
    first so rollback is itself reversible. Returns the restored source."""
    archives = list_archives(policy_path)
    if not archives:
        raise FileNotFoundError(
            f"no archived revisions in {history_dir(policy_path)} to roll back to"
        )
    latest = archives[-1]
    # Archive the current (rejected) policy so we can roll forward again.
    archive_current(policy_path)
    policy_path.write_text(latest.read_text(encoding="utf-8"), encoding="utf-8")
    return latest
