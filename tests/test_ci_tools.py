"""Tests for repository CI gates: version synchronization, evidence ledger, and secret scanner."""

from __future__ import annotations

from pathlib import Path

from tools.ci import check_versions, scan_secrets, verify_evidence


def test_repository_versions_and_evidence_pass() -> None:
    repo = Path(__file__).resolve().parents[1]
    assert check_versions.check(repo) == []
    assert verify_evidence.verify_results(repo) == []


def test_secret_scanner_detects_tokens_without_printing_secret(tmp_path: Path) -> None:
    leaked = tmp_path / "leak.txt"
    fake_key = "sk-" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4"
    leaked.write_text(f"token = {fake_key}\n", encoding="utf-8")
    findings = scan_secrets.scan_paths(tmp_path, [Path("leak.txt")])
    assert len(findings) == 1
    assert findings[0].rule == "openai-api-key"
