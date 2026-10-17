"""Test export orchestration without OpenSlide, MLflow or a slide fixture.

Segmentation dependencies are stubbed; these tests check the new transport and
descriptor flags, not the correctness or speed of image morphology.
Run: python -m unittest discover -s tests -p test_fibres_export_fast_path.py
"""
import ast
import math
from pathlib import Path
import time
import traceback
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def load_functions(filename, names, namespace):
    tree = ast.parse((ROOT / "preprocessing/masks" / filename).read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), filename, "exec"), namespace)


class ExportFastPathTest(unittest.TestCase):
    def test_array_export_matches_png_input_and_skips_unused_descriptors(self):
        calls = {"descriptor": 0, "png": 0}
        channel = np.array([[0.1, 0.4], [0.9, 0.7]])

        def descriptors(mask, area):
            calls["descriptor"] += 1
            return {"fiber_ratio": float(mask.sum() / area)}

        def save(mask, *args):
            calls["png"] += 1
            calls["saved_mask"] = mask.copy()
            return "test.png"

        ns = dict(np=np, math=math, time=time, traceback=traceback, Path=Path,
                  read_patch=lambda *a: (None, 0.35, {"scale_ratio": 2, "level": 1}),
                  extract_channels=lambda p: {"fast_blue": channel, "hsb_brightness_inverted": channel},
                  diameter_opening=lambda a, **k: a.copy(),
                  extract_bone_mask=lambda *a: (np.zeros((2, 2), dtype=bool), None),
                  threshold_yen=lambda *a, **k: 0.4,
                  drop_round_by_roundness=lambda a, *b: (a.copy(), {"dropped": 0, "tiny": 0}),
                  extract_descriptors=descriptors, save_clean_fibres_png=save)
        load_functions("fibres_and_bone_lvl1.py", {"effective_params", "process_single_tile"}, ns)
        params = dict(box_diagonal=30, bone_radius=80, max_reconstruction_dist_px=25,
                      min_bone_size_px=2000, min_area_px=15, marker_th=0.25, mask_th=0.15,
                      min_valid_tissue_fraction=0.01, nbins=1024, nucleus_um=10,
                      fixed_roundness=0.6, clean_fibres_png_dir="unused")
        task = dict(path="slide", slide_id="test", x=0, y=0)
        legacy = ns["process_single_tile"](task, params)
        self.assertEqual(legacy["status"], "ok")
        fast = ns["process_single_tile"](task, {**params, "return_clean_mask": True,
                                             "compute_descriptors": False})
        self.assertEqual(fast["status"], "ok")
        np.testing.assert_array_equal(fast["clean_mask"], calls["saved_mask"])
        self.assertEqual(calls["descriptor"], 1)
        self.assertEqual(calls["png"], 1)
        self.assertIsNone(fast["png_path"])
        self.assertIn("fiber_ratio", legacy["result"])
        self.assertNotIn("fiber_ratio", fast["result"])
        for key in ("read_seconds", "opening_seconds", "bone_seconds",
                    "fibre_morphology_seconds", "descriptors_seconds"):
            self.assertGreaterEqual(fast["timings"][key], 0)

    def test_direct_array_stitch_preserves_binary_values_clipping_and_overlap(self):
        ns = {"np": np}
        load_functions("fibres_slide_overlay.py", {"paste_union"}, ns)
        canvas = np.zeros((3, 3), dtype=np.uint8)
        mask = np.array([[True, False], [False, True]])
        patch = np.asarray(mask, dtype=np.uint8) * 255
        ns["paste_union"](canvas, patch, -1, -1)
        ns["paste_union"](canvas, patch, 1, 1)
        ns["paste_union"](canvas, np.zeros((2, 2), dtype=np.uint8), 0, 0)
        np.testing.assert_array_equal(canvas, np.eye(3, dtype=np.uint8) * 255)


if __name__ == "__main__":
    unittest.main()
