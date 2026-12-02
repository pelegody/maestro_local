"""Regressions for model-specific video frame-rate handling."""
from __future__ import annotations

import ast
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
WGP_PATH = ROOT / "app" / "wgp.py"


def _load_frame_rate_helper():
    tree = ast.parse(WGP_PATH.read_text(encoding="utf-8"), filename=str(WGP_PATH))
    names = {"get_model_fps", "get_computed_fps"}
    functions = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    namespace = {
        "get_model_def": lambda model_type: {
            "fps": 24 if model_type.startswith("minimax_h3") else 16,
        },
        "get_video_info": lambda _path: (29, None, None, None),
        "is_integer": lambda value: str(value).lstrip("-").isdigit(),
    }
    exec(
        compile(ast.Module(body=functions, type_ignores=[]), str(WGP_PATH), "exec"),
        namespace,
    )
    return namespace["get_computed_fps"]


class ModelFrameRateTests(unittest.TestCase):
    def test_minimax_h3_uses_its_fixed_rate_instead_of_control_video_rate(self):
        get_computed_fps = _load_frame_rate_helper()

        h3_fps = get_computed_fps(
            "control", "minimax_h3_fused_turbo", "control.mp4", None,
        )
        other_model_fps = get_computed_fps(
            "control", "other_model", "control.mp4", None,
        )

        self.assertEqual(h3_fps, 24)
        self.assertEqual(other_model_fps, 29)


if __name__ == "__main__":
    unittest.main()
