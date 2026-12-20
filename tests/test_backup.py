import os
import subprocess
from pathlib import Path


def test_scheduled_dump_failure_records_failure_and_waits_for_next_run(tmp_path):
    backups = tmp_path / "backups"
    backups.mkdir()
    media = tmp_path / "media"
    media.mkdir()
    for name, body in {
        "sleep": 'if [ -f "$BACKUP_DIR/tick" ]; then exit 42; fi; touch "$BACKUP_DIR/tick"',
        "flock": "exit 0",
        "pg_dump": "echo 'dump failed' >&2; exit 1",
        "psql": 'echo "$@" >> "$BACKUP_DIR/calls"',
    }.items():
        command = tmp_path / name
        command.write_text(f"#!/bin/sh\n{body}\n")
        command.chmod(0o700)

    result = subprocess.run(
        ["sh", Path(__file__).parents[1] / "ops/backup.sh", "loop"],
        env={
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "BACKUP_DIR": str(backups),
            "MEDIA_DIR": str(media),
            "BACKUP_ALLOW_UNENCRYPTED": "true",
        },
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 42  # Reached the next scheduled sleep.
    assert "dump failed" in result.stderr
    calls = (backups / "calls").read_text().splitlines()
    assert len(calls) == 1 and "status=failed" in calls[0]
    assert not list(backups.glob("rag-*"))
    assert not list(backups.glob(".work-*"))
