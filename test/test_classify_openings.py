import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
from shapely.affinity import affine_transform

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from classify_openings import (aligned_window_over_weak_door_arc, classify_opening,
                               classify_openings, duplicate_window_edge_strips,
                               narrow_irregular_window, structural_union)
from review_decisions import make_review_questions
from extract_rooms_v2 import known_opening_barrier


def fixture(arc=True, leaf=True):
    image = Image.new("RGB", (240, 240), "white")
    draw = ImageDraw.Draw(image)
    walls = [
        {"outer": [[40, 96], [100, 96], [100, 104], [40, 104]]},
        {"outer": [[160, 96], [220, 96], [220, 104], [160, 104]]},
    ]
    for wall in walls:
        draw.polygon([tuple(point) for point in wall["outer"]], fill="black")
    if leaf:
        draw.line((100, 96, 100, 40), fill="black", width=2)
    if arc:
        draw.arc((44, 40, 156, 152), 270, 360, fill="black", width=2)
    opening = {"outer": [[100, 96], [160, 96], [160, 104], [100, 104]],
               "source_class": "door"}
    data = {"meta": {"width": 240, "height": 240}, "walls": walls,
            "openings": [opening]}
    return data, np.asarray(image)


class ClassifyOpeningsTests(unittest.TestCase):
    def test_parallel_edge_masks_require_one_clear_bay_and_two_structural_jambs(self):
        data, _ = fixture(leaf=False, arc=False)
        gray = np.full((240, 240), 255, np.uint8)
        gray[96:111, 40:101] = gray[96:111, 160:221] = 0
        gray[[97, 105, 109], 101:160] = 30
        data["openings"] = [
            {"source_class": "door", "outer": [[105, 107], [155, 107], [155, 110], [105, 110]]},
            {"source_class": "window", "outer": [[101, 96], [160, 96], [160, 99], [101, 99]]},
        ]
        for variant in ("horizontal", "vertical", "missing_wall", "missing_rail", "pier", "blank"):
            with self.subTest(variant=variant):
                source, pixels = copy.deepcopy(data), gray.copy()
                if variant == "vertical":
                    pixels = pixels.T
                    for item in source["walls"] + source["openings"]:
                        item["outer"] = [point[::-1] for point in item["outer"]]
                elif variant == "missing_wall":
                    source["walls"].pop()
                elif variant == "missing_rail":
                    pixels[105, 101:160] = 255
                elif variant in ("pier", "blank"):
                    pixels[96:111, 130:134] = 0 if variant == "pier" else 255
                result = classify_openings(source, np.repeat(pixels[:, :, None], 3, axis=2))
                if variant in ("horizontal", "vertical"):
                    window, = result["windows"]
                    expected = [97, 100.5, 109, 159.5] if variant == "vertical" else [100.5, 97, 159.5, 109]
                    self.assertEqual(window["bbox"], expected)
                    self.assertEqual(window["classification"]["evidence"]["fragment_ids"], [1, 0])
                    walls = np.zeros(pixels.shape, np.uint8)
                    np.testing.assert_array_equal(known_opening_barrier(walls, [window]),
                                                  known_opening_barrier(walls, source["openings"]))
                else:
                    self.assertEqual(len(result["windows"]), 2)

    def test_truncated_window_requires_rails_up_to_the_supported_jamb(self):
        data, _ = fixture(leaf=False, arc=False)
        gray = np.full((240, 240), 255, np.uint8)
        gray[96:105, 40:101] = gray[96:105, 160:221] = 0
        gray[[97, 100, 103], 101:160] = 120
        for variant in ("end", "start_vertical", "missing_rail", "missing_wall", "pier"):
            with self.subTest(variant=variant):
                source, pixels = copy.deepcopy(data), gray.copy()
                a, b = (111, 160) if variant == "start_vertical" else (101, 150)
                source["openings"][0]["outer"] = [[a, 97], [b, 97], [b, 103], [a, 103]]
                if variant == "start_vertical":
                    pixels = pixels.T
                    for item in source["walls"] + source["openings"]:
                        item["outer"] = [p[::-1] for p in item["outer"]]
                elif variant == "missing_rail":
                    pixels[100, 150:160] = 255
                elif variant == "missing_wall":
                    source["walls"].pop()
                elif variant == "pier":
                    pixels[96:105, 130:134] = 0
                result = classify_openings(source, np.repeat(pixels[:, :, None], 3, axis=2))
                window, = result["windows"]
                if variant in ("end", "start_vertical"):
                    expected = [97, 101, 103, 160] if variant == "start_vertical" else [101, 97, 160, 103]
                    self.assertEqual(window["bbox"], expected)
                    self.assertEqual(window["classification"]["method"], "parallel_glazing_rails")
                else:
                    self.assertEqual(window["outer"], source["openings"][0]["outer"])

    def test_complementary_weak_fragments_need_a_continuous_frame_between_outer_jambs(self):
        data, _ = fixture(leaf=False, arc=False)
        gray = np.full((240, 240), 255, np.uint8)
        gray[96:105, 40:101] = gray[96:105, 160:221] = 0
        gray[[97, 100, 103], 101:160] = 120
        data["openings"] = [{"source_class": "door", "outer": [
            [a, 97], [b, 97], [b, 103], [a, 103]]} for a, b in ((135, 159), (101, 129))]
        for variant in ("horizontal", "vertical", "pier", "blank", "ambiguous"):
            with self.subTest(variant=variant):
                source, pixels = copy.deepcopy(data), gray.copy()
                if variant == "vertical":
                    pixels = pixels.T
                    for item in source["walls"] + source["openings"]:
                        item["outer"] = [point[::-1] for point in item["outer"]]
                elif variant == "pier":
                    pixels[96:105, 131:134] = 0
                elif variant == "blank":
                    pixels[96:105, 131:134] = 255
                elif variant == "ambiguous":
                    source["openings"].append(copy.deepcopy(source["openings"][0]))
                result = classify_openings(source, np.repeat(pixels[:, :, None], 3, axis=2))
                if variant in ("horizontal", "vertical"):
                    frame = [97, 101, 103, 160] if variant == "vertical" else [101, 97, 160, 103]
                    self.assertEqual([w["bbox"] for w in result["windows"]], [frame])
                    self.assertEqual(result["openings"], result["windows"])
                    self.assertEqual(result["windows"][0]["classification"]["evidence"]["fragment_ids"], [1, 0])
                    self.assertEqual(result["rejected_openings"][0]["classification"]["rejection"]["parent_id"], 1)
                else:
                    self.assertEqual(len(result["windows"]), len(source["openings"]))
                    self.assertFalse(result["rejected_openings"])

    def test_fragmented_thin_pane_is_measured_and_its_partial_mask_is_removed(self):
        data, _ = fixture(leaf=False, arc=False)
        gray = np.full((240, 240), 255, np.uint8)
        gray[96:105, 40:101] = gray[96:105, 160:221] = 0
        gray[[97, 100, 103], 101:160] = 120
        fragment = [[102, 97], [158, 97], [158, 103]]
        partial = [[119, 97], [158, 97], [158, 103], [119, 103]]
        data["openings"] = [{"outer": fragment, "source_class": "window"},
                            {"outer": partial, "source_class": "door"}]
        result = classify_openings(data, np.repeat(gray[:, :, None], 3, axis=2))
        self.assertEqual([w["bbox"] for w in result["windows"]], [[101, 97, 160, 103]])
        self.assertEqual(result["rejected_openings"][0]["classification"]["rejection"]["parent_id"], 0)
        for missing in ("rail", "jamb"):
            pixels = gray.copy()
            if missing == "rail":
                pixels[100, 101:160] = 255
            else:
                pixels[96:105, 160:221] = 255
            opening = dict(data["openings"][0], classification={})
            narrow_irregular_window(opening, pixels, structural_union(data["walls"]))
            self.assertEqual(opening["outer"], fragment)

    def test_short_end_fragment_of_antialiased_frame(self):
        data, _ = fixture(leaf=False, arc=False)
        gray = np.full((240, 240), 255, np.uint8)
        gray[96:105, 40:101] = gray[96:105, 160:221] = 0
        gray[[97, 103], 101:160] = 110
        gray[99:101, 101:160] = 160
        gray[99, 101:160:2] = gray[100, 102:160:2] = 155
        data["openings"] = [
            {"source_class": "window", "outer": [[101, 100], [101, 103], [160, 103], [160, 97],
                                                 [113, 97], [120, 100], [119, 103], [103, 103]]},
            {"source_class": "door", "outer": [[101, 97], [119, 97], [119, 103], [101, 103]]},
        ]
        for variant in ("end", "middle", "pier", "no_centre_stroke"):
            with self.subTest(variant=variant):
                source, pixels = copy.deepcopy(data), gray.copy()
                if variant == "middle":
                    for point in source["openings"][1]["outer"]:
                        point[0] += 18
                elif variant == "pier":
                    pixels[96:105, 130:134] = 0
                elif variant == "no_centre_stroke":
                    pixels[99:101, 101:160] = 255
                result = classify_openings(source, np.repeat(pixels[:, :, None], 3, axis=2))
                if variant == "end":
                    self.assertEqual([w["bbox"] for w in result["windows"]], [[101, 97, 160, 103]])
                    self.assertEqual(result["rejected_openings"][0]["classification"]["rejection"]["parent_id"], 0)
                else:
                    self.assertFalse(result["rejected_openings"])

    def test_irregular_window_requires_unique_ruled_strip_and_both_wall_ends(self):
        raster = np.full((110, 130), 255, np.uint8)
        raster[30:40, 10:20] = raster[30:40, 101:110] = 110
        raster[[33, 35], 20:101] = 200
        walls = structural_union([{"outer": [[a, 28], [b, 28], [b, 42], [a, 42]]}
                                  for a, b in ((10, 20), (101, 110))])
        contour = [[20, 30], [97, 30], [97, 34], [48, 35], [42, 64], [40, 36], [20, 35]]
        for vertical in (False, True):
            pixels = raster.T if vertical else raster
            points = [p[::-1] for p in contour] if vertical else contour
            support = affine_transform(walls, [0, 1, 1, 0, 0, 0]) if vertical else walls
            window = {"source_class": "window", "outer": points, "classification": {}}
            narrow_irregular_window(window, pixels, support)
            self.assertEqual(window["bbox"], [30, 20, 39, 101] if vertical else [20, 30, 101, 39])
            self.assertEqual(window["classification"]["evidence"]["source_outer"], points)
        for remove in ("rails", "jamb"):
            partial = raster.copy()
            if remove == "rails":
                partial[30:40, 20:101] = 255
            else:
                partial[30:40, 101:110] = 255
            window = {"source_class": "window", "outer": contour, "classification": {}}
            narrow_irregular_window(window, partial, walls)
            self.assertEqual(window["outer"], contour)

    def test_leaf_and_arc_confirm_door_without_mutating_source(self):
        data, rgb = fixture()
        before = copy.deepcopy(data)
        result = classify_openings(data, rgb)
        self.assertEqual(len(result["doors"]), 1)
        self.assertEqual(result["windows"], [])
        self.assertEqual(result["doors"][0]["classification"]["method"], "jamb_leaf_and_arc")
        self.assertGreaterEqual(result["doors"][0]["classification"]["evidence"]["arc_hits"], 7)
        self.assertEqual(data, before)

        data["walls"] = data["walls"][:1]
        result = classify_openings(data, rgb)
        self.assertEqual(result["doors"], [])
        uncertain = result["windows"][0]["classification"]
        self.assertEqual(uncertain["method"], "door_arc_missing_jamb")
        self.assertFalse(uncertain["confirmed"])
        self.assertTrue(uncertain["requires_review"])
        self.assertEqual(uncertain["evidence"]["jamb_support"], [3, 0])
        questions = make_review_questions(result, {"issues": []}, "test-image-hash")
        self.assertEqual(len(questions), 1)
        self.assertEqual(questions[0]["reasons"], ["door_arc_missing_jamb"])

    def test_leaf_or_arc_alone_remains_window(self):
        for arc, leaf in ((False, True), (True, False), (False, False)):
            with self.subTest(arc=arc, leaf=leaf):
                data, rgb = fixture(arc=arc, leaf=leaf)
                result = classify_openings(data, rgb)
                self.assertEqual(result["doors"], [])
                self.assertEqual(len(result["windows"]), 1)
                self.assertFalse(result["windows"][0]["classification"]["confirmed"])

    def test_source_door_with_two_jambs_accepts_diagonal_leaf_without_arc(self):
        data, rgb = fixture(arc=False, leaf=False)
        image = Image.fromarray(rgb)
        ImageDraw.Draw(image).line((100, 96, 142, 54), fill="black", width=2)
        result = classify_openings(data, np.asarray(image))
        self.assertEqual(len(result["doors"]), 1)
        classification = result["doors"][0]["classification"]
        self.assertEqual(classification["method"], "source_door_two_jamb_diagonal_leaf")
        self.assertTrue(classification["requires_review"])
        self.assertEqual(classification["evidence"]["jamb_support"], [3, 3])

        data["walls"] = data["walls"][:1]
        result = classify_openings(data, np.asarray(image))
        self.assertEqual(result["doors"], [])

    def test_source_window_needs_two_wall_jambs_to_override_semantics(self):
        data, rgb = fixture()
        data["openings"][0]["source_class"] = "window"
        result = classify_openings(data, rgb)
        self.assertEqual(len(result["doors"]), 1)
        self.assertEqual(result["doors"][0]["classification"]["evidence"]["jamb_support"],
                         [3, 3])

        data["walls"] = data["walls"][:1]
        result = classify_openings(data, rgb)
        self.assertEqual(result["doors"], [])
        self.assertFalse(result["windows"][0]["classification"]["requires_review"])

    def test_window_on_detached_thin_furniture_line_is_rejected(self):
        def rectangle(x1, y1, x2, y2):
            return {"outer": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]}

        walls = [rectangle(20, 20, 380, 30), rectangle(20, 20, 30, 280),
                 rectangle(370, 20, 380, 280), rectangle(20, 270, 380, 280),
                 rectangle(250, 98, 340, 99)]
        opening = {"outer": [[325, 100], [374, 100], [374, 114], [325, 114]],
                   "source_class": "window"}
        data = {"meta": {"width": 400, "height": 300}, "walls": walls,
                "openings": [opening]}
        image = Image.new("RGB", (400, 300), "white")
        draw = ImageDraw.Draw(image)
        for wall in walls:
            draw.polygon([tuple(point) for point in wall["outer"]], fill="black")
        result = classify_openings(data, np.asarray(image))
        self.assertEqual(result["doors"], [])
        self.assertEqual(result["windows"], [])
        self.assertEqual(result["openings"], [])
        self.assertEqual(len(result["rejected_openings"]), 1)
        classification = result["rejected_openings"][0]["classification"]
        self.assertEqual(classification["method"], "rejected_detached_thin_wall_window")
        self.assertTrue(classification["rejection"]["detached_linework"])

    def test_legacy_gap_classifier_keeps_perpendicular_line_signal(self):
        data, rgb = fixture(arc=False, leaf=True)
        gray = np.asarray(Image.fromarray(rgb).convert("L"))
        opening_type, evidence = classify_opening(gray, data["openings"][0])
        self.assertEqual(opening_type, "door")
        self.assertTrue(evidence)

    def test_coordinate_mismatch_is_rejected(self):
        data, rgb = fixture()
        data["meta"]["width"] = 100
        with self.assertRaises(ValueError):
            classify_openings(data, rgb)

    def test_narrow_edge_strip_is_duplicate_but_adjacent_window_is_not(self):
        def window(uid, x1, y1, x2, y2):
            return {"id": uid, "outer": [[x1, y1], [x2, y1],
                                           [x2, y2], [x1, y2]]}
        windows = [window(0, 100, 50, 124, 110),
                   window(1, 118, 60, 124, 108),
                   window(2, 100, 125, 124, 175),
                   window(3, 140, 60, 146, 108),
                   window(4, 100, 55, 122, 105)]
        self.assertEqual(set(duplicate_window_edge_strips(windows)), {1})
        self.assertEqual(duplicate_window_edge_strips(windows)[1]["parent_id"], 0)

    def test_duplicate_strip_is_rejected_with_diagnostic(self):
        def opening(x1, y1, x2, y2):
            return {"outer": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                    "source_class": "window"}
        data = {"meta": {"width": 240, "height": 240}, "walls": [],
                "openings": [opening(100, 50, 124, 110),
                             opening(118, 60, 124, 108),
                             opening(100, 125, 124, 175)]}
        result = classify_openings(data, np.full((240, 240, 3), 255, np.uint8))
        self.assertEqual([item["id"] for item in result["windows"]], [0, 2])
        self.assertEqual([item["id"] for item in result["openings"]], [0, 2])
        self.assertEqual([item["id"] for item in result["rejected_openings"]], [1])
        self.assertEqual(result["rejected_openings"][0]["classification"]["method"],
                         "rejected_duplicate_window_edge_strip")

    def test_long_weak_door_arc_needs_aligned_supported_window(self):
        def opening(uid, x1, y1, x2, y2, arc=None):
            return {"id": uid, "outer": [[x1, y1], [x2, y1],
                                           [x2, y2], [x1, y2]],
                    "classification": {"evidence": {"arc_hits": arc} if arc else None}}
        upper = opening(1, 85, 50, 110, 210, 7)
        lower = opening(2, 85, 254, 110, 414)
        with patch("classify_openings.wall_jamb_support", return_value=[3, 3]):
            evidence = aligned_window_over_weak_door_arc(
                upper, [lower], None, (661, 1000, 3))
            self.assertEqual(evidence["aligned_window_id"], 2)
            self.assertEqual(evidence["weak_arc_hits"], 7)
            self.assertIsNone(aligned_window_over_weak_door_arc(
                opening(3, 85, 50, 110, 210, 9), [lower], None, (661, 1000, 3)))
            self.assertIsNone(aligned_window_over_weak_door_arc(
                opening(4, 85, 50, 110, 140, 7), [lower], None, (661, 1000, 3)))

    def test_reclassified_window_cannot_support_another_door(self):
        def opening(y1, y2):
            return {"outer": [[85, y1], [110, y1],
                              [110, y2], [85, y2]]}
        data = {"meta": {"width": 1000, "height": 661}, "walls": [],
                "openings": [opening(50, 210), opening(254, 414)]}
        rgb = np.full((661, 1000, 3), 255, np.uint8)
        with patch("classify_openings.classify_opening_with_leaf",
                   return_value=("door", {"arc_hits": 7})), \
             patch("classify_openings.aligned_window_over_weak_door_arc",
                   side_effect=lambda door, windows, *_: {"aligned_window_id": 99}
                   if door["id"] == 0 else None) as alignment:
            result = classify_openings(data, rgb)
        self.assertEqual([item["id"] for item in result["windows"]], [0])
        self.assertEqual([item["id"] for item in result["doors"]], [1])
        self.assertTrue(all(len(call.args[1]) == 0 for call in alignment.call_args_list))


if __name__ == "__main__":
    unittest.main()
