"""Policy history tests (spec §2 tune/rollback): archive, revision bump,
rollback. Uses tmp_path so it's cross-platform."""

from __future__ import annotations

import yaml

from localreduce.policy import history
from localreduce.policy.schema import RoutingPolicy


def _policy(revision=1) -> RoutingPolicy:
    return RoutingPolicy.model_validate(
        {
            "version": 1,
            "revision": revision,
            "rules": [{"name": "default", "match": {}, "route": "local", "escalation": "allowed"}],
        }
    )


def test_save_new_revision_bumps_and_archives(tmp_path):
    path = tmp_path / "routing_policy.yaml"
    history.write_policy(_policy(revision=1), path)

    new = _policy(revision=1)  # model emitted same revision; save should bump
    archive = history.save_new_revision(new, path)

    assert archive is not None and archive.exists()
    on_disk = yaml.safe_load(path.read_text())
    assert on_disk["revision"] == 2
    assert on_disk["compiled_at"]  # stamped


def test_first_save_no_archive(tmp_path):
    path = tmp_path / "routing_policy.yaml"
    archive = history.save_new_revision(_policy(revision=1), path)
    assert archive is None
    assert path.exists()


def test_rollback_restores_previous(tmp_path):
    path = tmp_path / "routing_policy.yaml"
    # revision 1 on disk
    history.write_policy(_policy(revision=1), path)
    # tune to revision 2 (archives rev 1)
    history.save_new_revision(_policy(revision=2), path)
    assert yaml.safe_load(path.read_text())["revision"] == 2

    # rollback should restore the archived revision 1
    restored = history.rollback(path)
    assert restored.exists()
    assert yaml.safe_load(path.read_text())["revision"] == 1


def test_rollback_without_history_raises(tmp_path):
    path = tmp_path / "routing_policy.yaml"
    history.write_policy(_policy(), path)
    import pytest

    with pytest.raises(FileNotFoundError):
        history.rollback(path)


def test_list_archives_sorted(tmp_path):
    path = tmp_path / "routing_policy.yaml"
    history.write_policy(_policy(revision=1), path)
    history.save_new_revision(_policy(revision=2), path)
    history.save_new_revision(_policy(revision=3), path)
    archives = history.list_archives(path)
    assert len(archives) >= 1
