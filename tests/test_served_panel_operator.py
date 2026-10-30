"""Regression checks for fresh observation ordering and unscorable smoke exposure."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from research.bl_served_search import served_panel_operator as operator
from research.bl_served_search import served_tick_probe as probe


@pytest.mark.parametrize("mode", ["smoke", "control", "contention"])
def test_first_observation_refusal_never_launches_exposure(monkeypatch, tmp_path, mode):
    calls = []
    monkeypatch.setattr(operator, "source_binding", lambda: {"commit": "a" * 40})

    def refuse(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=2)

    monkeypatch.setattr(operator.subprocess, "run", refuse)
    assert (
        operator.main(
            ["--mode", mode, "--ordinary-desktop-use", "--output", str(tmp_path / "attempt")]
        )
        == 2
    )
    assert len(calls) == 1
    assert "--host-only-seconds" in calls[0]
    assert calls[0][calls[0].index("--host-only-seconds") + 1] == "120"
    assert not list((tmp_path / "attempt").glob("served-tick-*/raw.json"))


def test_operator_requires_actual_use_declaration_before_outputs(monkeypatch, tmp_path):
    monkeypatch.setattr(operator, "source_binding", lambda: pytest.fail("too late"))
    with pytest.raises(SystemExit):
        operator.main(["--mode", "control", "--output", str(tmp_path / "attempt")])
    assert not (tmp_path / "attempt").exists()


@pytest.mark.parametrize("manifest_id", [probe.W0_MANIFEST_ID, probe.W1_K1_MANIFEST_ID])
def test_tiny_pipeline_cannot_be_scored_and_preserves_frozen_input(
    monkeypatch, tmp_path, manifest_id
):
    manifest = json.loads(Path(probe.MANIFEST_PATHS[manifest_id]).read_text())
    before = json.dumps(manifest, sort_keys=True)
    captured = []

    def run(tiny, output, monitor):
        captured.append(tiny)
        return {"manifest": tiny}

    monkeypatch.setattr(probe, "run_panel", run)
    raw = probe.run_pipeline_smoke(manifest, tmp_path, None)
    assert json.dumps(manifest, sort_keys=True) == before
    assert captured[0]["measured_ticks"] == (72 if manifest["workers"] == 1 else 3)
    assert [c["arm"] for c in captured[0]["order"]] == manifest["arms"]
    assert probe.reduce_trace(raw)["verdict"] == "INVALID"
    with pytest.raises(ValueError, match="frozen.*exposure"):
        probe.preflight(captured[0])


def test_pipeline_smoke_cannot_bypass_original_observation(tmp_path):
    with pytest.raises(SystemExit):
        probe.main(["--pipeline-smoke", "--output", str(tmp_path / "attempt")])
    assert not (tmp_path / "attempt").exists()
