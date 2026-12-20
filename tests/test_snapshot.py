"""The snapshot tool writes keyframes, a contact sheet and a camera log."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.snapshot import snapshot, span_jumps


def test_snapshot_short_flight(tmp_path: Path) -> None:
    log = snapshot("orbital_gym/TwoStageToOrbit-v0", tmp_path, every=20, tail=8, max_steps=40)
    assert len(log) == 41
    assert (tmp_path / "sheet.png").exists() and (tmp_path / "frame_00000.png").exists()
    assert (tmp_path / "frame_00040.png").exists()  # the last frame is always kept
    saved = json.loads((tmp_path / "camera.json").read_text())
    assert {"t", "view_span", "blend", "focus", "altitude", "mode"} <= saved[0].keys()
    assert len(span_jumps(log)) == 10
