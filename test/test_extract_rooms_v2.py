import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from extract_rooms_v2 import (axis_pairs, endpoint_wall_arc_candidates, exterior_envelope_candidate, extract_rooms,
                              gap_candidates, leak_measurement_bbox, prune_redundant_weak_closures,
                              room_candidates, unrelated_leaf_closures)
from shapely.geometry import Polygon
from shapely.ops import unary_union


def rectangle(x1, y1, x2, y2):
    return {"outer": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], "holes": []}


def source(walls, leaf=False):
    image = Image.new("RGB", (400, 300), "white")
    draw = ImageDraw.Draw(image)
    for wall in walls:
        draw.polygon([tuple(p) for p in wall["outer"]], fill="black")
        for hole in wall.get("holes", []):
            draw.polygon([tuple(p) for p in hole], fill="white")
    if leaf:
        draw.line((150, 270, 150, 230), fill="black", width=2)
    return {"meta": {"width": 400, "height": 300}, "walls": walls,
            "doors": [], "windows": []}, np.asarray(image)


class RoomsTests(unittest.TestCase):
    def test_wall_flank_opposite_a_corner_is_not_a_blank_door(self):
        from unmarked_gap_layout import aligned_jambs

        ink = np.zeros((70, 90), np.uint8)
        ink[10:60, 16:20] = 1
        ink[30:34, 40:70] = 1
        ink[30:60, 40:44] = 1
        candidate = rectangle(19, 30, 40, 33)
        self.assertFalse(aligned_jambs(ink, candidate))
        ink[30:34, 3:20] = 1
        self.assertTrue(aligned_jambs(ink, candidate))

    def test_repeated_blank_gaps_need_separate_rooms_and_keep_passage_choice(self):
        from recover_openings_v2 import recover_openings
        from review_decisions import apply_review_decisions, make_review_questions
        from unmarked_gap_layout import reconcile_unmarked_gaps

        walls = [rectangle(40, 40, 75, 47), rectangle(117, 40, 340, 47),
                 rectangle(40, 47, 47, 172), rectangle(333, 47, 340, 172),
                 rectangle(40, 165, 200, 172), rectangle(230, 165, 340, 172)]
        for x in (145, 245):
            walls.extend([rectangle(x, 47, x+6, 90), rectangle(x, 120, x+6, 165)])
        data, rgb = source(walls)
        rgb = rgb.copy()
        rgb[[40, 44, 47], 76:117] = 60
        window = dict(rectangle(75, 40, 117, 47), id=0, type="window", source_class="window")
        data.update(windows=[window], openings=[window])
        rooms, _, _ = extract_rooms(data, rgb)
        classified, _, _ = recover_openings(data, rooms, rgb)
        trial, rebuilt, _, _, report = reconcile_unmarked_gaps(classified, rooms, rgb)
        self.assertEqual(len(rebuilt["rooms"]), 3)
        self.assertEqual(len(report["door_ids"]), 3)
        self.assertFalse(classified["doors"])
        q = next(q for q in make_review_questions(trial, {}, "image")
                 if "unmarked_exterior_gap" in q["reasons"])
        answer = dict(opening_id=q["opening_id"], fingerprint=q["fingerprint"], choice="open_passage")
        updated = apply_review_decisions(trial, dict(version=1, image_sha256="image", answers=[answer]), "image")
        self.assertEqual(len(updated["passages"]), 1)
        self.assertEqual(len(extract_rooms(updated, rgb)[0]["rooms"]), 3)
        # A break visible in the raster alone leaves one proposed room connected
        # to the outside, even if the segmentation still supports its contour.
        rgb[92:128, 333:341] = 255
        self.assertIsNone(reconcile_unmarked_gaps(classified, rooms, rgb))

    def test_leak_measurement_discounts_verified_remote_dimension_lines(self):
        walls = np.zeros((200, 200), np.uint8)
        cv2.rectangle(walls, (50, 50), (170, 170), 255, 4)
        cv2.line(walls, (110, 50), (110, 170), 255, 4)
        for end in (50, 170):
            cv2.rectangle(walls, (end-2, 8), (end+2, 14), 255, -1)
            cv2.rectangle(walls, (8, end-2), (14, end+2), 255, -1)
        for turns in range(4):
            for gap in (False, True):
                with self.subTest(turns=turns, gap=gap):
                    mask = walls.copy()
                    if gap:
                        mask[45:56, 125:155] = 0
                    gray = cv2.bitwise_not(mask)
                    self.assertIsNone(leak_measurement_bbox(mask, gray, mask))
                    cv2.line(gray, (50, 11), (170, 11), 80)
                    cv2.line(gray, (11, 50), (11, 170), 80)
                    mask, gray = (np.rot90(a, turns).copy() for a in (mask, gray))
                    bounds = leak_measurement_bbox(mask, gray, mask)
                    rooms, info = room_candidates(mask, mask, np.zeros_like(mask), bounds)
                    self.assertEqual(len(rooms), 1 if gap else 2)
                    # Window recovery serializes comparisons of these fractions as JSON booleans.
                    self.assertIs(type(info["outside_fraction_in_structure"] < .3), bool)
                    self.assertGreater(info["outside_fraction_in_wall_bbox"], .25)
                    if gap:
                        self.assertGreater(info["outside_fraction_in_structure"], .4)
                    else:
                        self.assertLess(info["outside_fraction_in_structure"], .01)

    def test_leak_measurement_keeps_margin_connected_by_an_opening(self):
        walls = np.zeros((200, 200), np.uint8)
        cv2.rectangle(walls, (50, 50), (170, 170), 255, 4)
        for end in (50, 170):
            cv2.rectangle(walls, (end-2, 8), (end+2, 14), 255, -1)
        gray = cv2.bitwise_not(walls)
        cv2.line(gray, (50, 11), (170, 11), 80)
        self.assertIsNotNone(leak_measurement_bbox(walls, gray, walls))
        barrier = walls.copy()
        cv2.line(barrier, (50, 14), (50, 50), 255, 4)
        self.assertIsNone(leak_measurement_bbox(walls, gray, barrier))

    def test_reviewed_interior_gap_separates_rooms_on_one_shared_axis(self):
        from add_openings import door_width_cm
        from recover_openings_v2 import recover_openings
        from review_decisions import apply_review_decisions, make_review_questions
        from reviewed_room_axes import reviewed_room_axes

        walls = [rectangle(40, 40, 280, 47), rectangle(40, 47, 47, 170),
                 rectangle(273, 47, 280, 170), rectangle(40, 165, 130, 172),
                 rectangle(157, 165, 280, 172), rectangle(170, 47, 176, 88),
                 rectangle(170, 119, 176, 170)]
        data, rgb = source(walls)
        rooms, _, _ = extract_rooms(data, rgb)
        classified, _, _ = recover_openings(data, rooms, rgb)
        self.assertEqual(classified["doors"], [])
        exterior, interior = make_review_questions(classified, {}, "image")
        self.assertEqual(interior["reasons"], ["unmarked_interior_gap"])
        self.assertEqual(interior["center"], [173, 103.5])
        answers = [dict(opening_id=q["opening_id"], fingerprint=q["fingerprint"], choice="door")
                   for q in (exterior, interior)]
        for choice in ("door", "open_passage", "ignore"):
            answers[1]["choice"] = choice
            reviewed = apply_review_decisions(classified, dict(version=1, image_sha256="image",
                                                                answers=answers), "image")
            rooms, _, _ = extract_rooms(reviewed, rgb)
            shapes = [Polygon(r["polygon"]) for r in rooms["rooms"]]
            axes = reviewed_room_axes(rooms, shapes, rgb[:, :, 0], 3)
            if choice == "ignore":
                self.assertEqual(len(shapes), 1)
                self.assertIsNone(axes)
                continue
            self.assertEqual(len(axes), 2)
            self.assertEqual(axes[0].boundary.intersection(axes[1].boundary).bounds,
                             (173, 43.5, 173, 168.5))
            if choice == "door":
                self.assertEqual(door_width_cm(93, reviewed["doors"][-1]), 93)
            else:
                self.assertEqual(len(reviewed["passages"]), 1)

    def test_single_exterior_leak_requires_a_type_before_export(self):
        from recover_openings_v2 import recover_openings
        from review_decisions import apply_review_decisions, make_review_questions
        from validate_recognition import validate_recognition

        walls = [rectangle(40, 40, 280, 47), rectangle(40, 47, 47, 170),
                 rectangle(273, 47, 280, 170), rectangle(40, 165, 130, 172),
                 rectangle(157, 165, 280, 172)]
        data, rgb = source(walls)
        rooms, _, _ = extract_rooms(data, rgb)
        quality = validate_recognition(rooms)
        self.assertEqual(len(rooms["rooms"]), 1)
        self.assertIn("unconfirmed_exterior_gap", [i["code"] for i in quality["issues"]])
        self.assertFalse(quality["export_allowed"])
        classified, _, _ = recover_openings(data, rooms, rgb)
        question, = make_review_questions(classified, quality, "source")
        self.assertEqual(question["choices"], ["door", "open_passage", "ignore"])
        for choice, expected in (("door", (1, 1, 0)), ("open_passage", (1, 0, 1)),
                                 ("ignore", (0, 0, 0))):
            answer = dict(opening_id=question["opening_id"], fingerprint=question["fingerprint"], choice=choice)
            reviewed = apply_review_decisions(classified, dict(version=1, image_sha256="source", answers=[answer]), "source")
            result, _, _ = extract_rooms(reviewed, rgb)
            self.assertEqual(tuple(len(result[key]) for key in ("rooms", "doors", "passages")), expected)
            self.assertIsNone(result["diagnostics"]["unconfirmed_exterior_gap"])

    def test_leaf_behind_partition_cannot_close_a_neighbouring_gap(self):
        barrier = np.zeros((100, 140), np.uint8)
        cv2.rectangle(barrier, (10, 10), (130, 90), 255, 3)
        cv2.line(barrier, (70, 10), (70, 90), 255, 3)
        cv2.line(barrier, (10, 50), (40, 50), 255, 3)
        door = {"start": [40, 50], "end": [70, 50], "width": 4, "evidence": "door_leaf"}
        gray = cv2.bitwise_not(barrier)
        with patch("extract_rooms_v2.diagonal_leaf_with_jambs") as diagonal:
            diagonal.return_value = {"hinge": [70, 50], "tip": [90, 30]}
            walls = Polygon()
            self.assertEqual(unrelated_leaf_closures(barrier, [door], gray, walls), [door])
            diagonal.return_value["tip"] = [50, 30]
            self.assertEqual(unrelated_leaf_closures(barrier, [door], gray, walls), [])

    def test_supported_window_edge_seal_recovers_leaked_room_only_in_barrier(self):
        walls = [rectangle(20, 20, 80, 40), rectangle(305, 20, 380, 40),
                 rectangle(20, 20, 30, 280), rectangle(370, 20, 380, 280),
                 rectangle(20, 270, 380, 280)]
        data, rgb = source(walls)
        window = rectangle(88, 20, 297, 40)
        window["id"] = 7
        data["windows"] = [window]
        result, _, inferred = extract_rooms(data, rgb)
        self.assertEqual(len(result["rooms"]), 1)
        self.assertEqual(result["diagnostics"]["window_edge_seals"][0]["window_id"], 7)
        self.assertTrue(np.any(inferred))
        self.assertEqual(result["windows"], [window])

    def test_topology_only_window_closes_mask_without_becoming_exported_window(self):
        walls = [rectangle(20, 20, 80, 40), rectangle(305, 20, 380, 40),
                 rectangle(20, 20, 30, 280), rectangle(370, 20, 380, 280),
                 rectangle(20, 270, 380, 280)]
        data, rgb = source(walls)
        window = rectangle(88, 20, 297, 40)
        window["id"] = 7
        data["topology_only_openings"] = [window]
        data["rejected_openings"] = [{**window,
                                      "reject_reason": ["duplicate_parallel_window_layer"]}]
        result, _, _ = extract_rooms(data, rgb)
        self.assertEqual(len(result["rooms"]), 1)
        self.assertEqual(result["windows"], [])
        self.assertEqual(result["topology_only_openings"], [window])
        self.assertFalse(any("изолированных тонких линиях" in warning
                             for warning in result["diagnostics"]["warnings"]))
        window["topology_mask_use"] = False
        excluded, _, _ = extract_rooms(data, rgb)
        self.assertEqual(len(excluded["rooms"]), 0)
        self.assertEqual(excluded["topology_only_openings"], [window])

    def test_transverse_wall_candidate_requires_arc_and_two_wall_sides(self):
        barrier = np.zeros((300, 400), np.uint8)
        cv2.rectangle(barrier, (20, 145), (150, 155), 255, -1)
        cv2.rectangle(barrier, (200, 50), (210, 250), 255, -1)
        gray = np.full_like(barrier, 255)
        walls = unary_union([Polygon(rectangle(20, 145, 150, 155)["outer"]),
                             Polygon(rectangle(200, 50, 210, 250)["outer"])])
        endpoints = [{"point": np.array([150., 150.]),
                      "direction": np.array([1., 0.]), "width": 10.}]
        with patch("extract_rooms_v2.leaf_and_arc", return_value=None):
            self.assertEqual(endpoint_wall_arc_candidates(
                barrier, gray, endpoints, 10., walls), [])
        with patch("extract_rooms_v2.leaf_and_arc", return_value={"arc_hits": 9}):
            candidates = endpoint_wall_arc_candidates(barrier, gray, endpoints, 10., walls)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["method"], "endpoint_to_wall_arc")
        cv2.rectangle(barrier, (200, 50), (210, 250), 0, -1)
        cv2.rectangle(barrier, (200, 145), (210, 155), 255, -1)
        with patch("extract_rooms_v2.leaf_and_arc", return_value={"arc_hits": 9}):
            self.assertEqual(endpoint_wall_arc_candidates(
                barrier, gray, endpoints, 10., walls), [])

    def test_transverse_arc_cannot_split_an_already_enclosed_room(self):
        walls = [rectangle(20, 20, 380, 30), rectangle(20, 20, 30, 280),
                 rectangle(370, 20, 380, 280), rectangle(20, 270, 380, 280),
                 rectangle(20, 145, 150, 155), rectangle(200, 20, 210, 280)]
        data, rgb = source(walls)
        candidate = {"start": [150., 150.], "end": [200., 150.], "width": 10.,
                     "length": 50., "alignment": 1., "evidence": "door_leaf",
                     "method": "endpoint_to_wall_arc"}
        with patch("extract_rooms_v2.endpoint_wall_arc_candidates", return_value=[candidate]):
            result, _, _ = extract_rooms(data, rgb)
        phase = next(p for p in result["diagnostics"]["passes"]
                     if p["name"] == "transverse_arc")
        self.assertFalse(phase["accepted"])
        self.assertEqual(phase["rejected_candidates"], 1)
        self.assertFalse(any(c["method"] == "endpoint_to_wall_arc"
                             for c in result["diagnostics"]["temporary_closures"]))

    def test_axis_sampling_rows_do_not_shift_with_barrier_thickness(self):
        barrier = np.zeros((300, 400), np.uint8)
        cv2.rectangle(barrier, (20, 120), (140, 160), 255, -1)
        cv2.rectangle(barrier, (220, 120), (380, 160), 255, -1)
        first = axis_pairs(barrier, 27, sampling_thickness=26)
        second = axis_pairs(barrier, 28, sampling_thickness=26)
        first_rows = [int(a["point"][1]) for a, b in first if 70 < b["point"][0] - a["point"][0] < 90]
        second_rows = [int(a["point"][1]) for a, b in second if 70 < b["point"][0] - a["point"][0] < 90]
        self.assertIn(144, first_rows)
        self.assertIn(144, second_rows)

    def test_missed_exterior_door_is_closed_only_for_topology(self):
        walls = [rectangle(20, 20, 380, 30), rectangle(20, 20, 30, 280),
                 rectangle(370, 20, 380, 280), rectangle(20, 270, 150, 280),
                 rectangle(190, 270, 380, 280)]
        data, rgb = source(walls, leaf=True)
        result, _, inferred = extract_rooms(data, rgb)
        self.assertEqual(len(result["rooms"]), 1)
        self.assertTrue(np.any(inferred))
        self.assertTrue(result["rooms"][0]["uncertain"])
        self.assertEqual(result["walls"], walls)
        self.assertTrue(result["diagnostics"]["warnings"])

    def test_unmarked_wide_passage_is_not_closed(self):
        walls = [rectangle(20, 20, 380, 30), rectangle(20, 20, 30, 280),
                 rectangle(370, 20, 380, 280), rectangle(20, 270, 380, 280),
                 rectangle(195, 20, 205, 120), rectangle(195, 180, 205, 280)]
        data, rgb = source(walls)
        result, _, inferred = extract_rooms(data, rgb)
        self.assertEqual(len(result["rooms"]), 1)
        self.assertFalse(np.any(inferred))
        self.assertFalse(result["rooms"][0]["uncertain"])

    def test_facing_wall_caps_propose_partition_without_closing_passage(self):
        walls = [rectangle(20, 20, 380, 30), rectangle(20, 20, 30, 280),
                 rectangle(370, 20, 380, 280), rectangle(20, 270, 380, 280),
                 rectangle(195, 20, 205, 130), rectangle(195, 170, 205, 280)]
        data, rgb = source(walls)
        result, _, inferred = extract_rooms(data, rgb)
        self.assertEqual(len(result["rooms"]), 1)
        self.assertFalse(np.any(inferred))
        proposals = result["diagnostics"]["possible_room_partitions"]
        self.assertEqual(len(proposals), 1)
        self.assertEqual(proposals[0]["rooms_if_closed"], 2)
        self.assertEqual(proposals[0]["evidence"], "facing_wall_caps_only")
        self.assertNotIn("unconfirmed_leaf_hint", proposals[0])

    def test_nearly_closed_leaf_is_only_a_partition_review_hint(self):
        walls = [rectangle(20, 20, 380, 30), rectangle(20, 20, 30, 280),
                 rectangle(370, 20, 380, 280), rectangle(20, 270, 380, 280),
                 rectangle(195, 20, 205, 130), rectangle(195, 170, 205, 280)]
        data, rgb = source(walls)
        image = Image.fromarray(rgb)
        ImageDraw.Draw(image).line((170, 170, 158, 132), fill="black", width=2)
        unrelated, _, _ = extract_rooms(data, np.asarray(image))
        self.assertNotIn("unconfirmed_leaf_hint",
                         unrelated["diagnostics"]["possible_room_partitions"][0])

        image = Image.fromarray(rgb)
        ImageDraw.Draw(image).line((200, 170, 188, 132), fill="black", width=2)
        result, _, inferred = extract_rooms(data, np.asarray(image))
        self.assertEqual(len(result["rooms"]), 1)
        self.assertFalse(np.any(inferred))
        self.assertEqual(result["doors"], [])
        hint = result["diagnostics"]["possible_room_partitions"][0]["unconfirmed_leaf_hint"]
        self.assertLess(abs(hint["swing_angle_degrees"]), 25)
        self.assertEqual(hint["jamb_support"], [3, 3])

    def test_exterior_gap_is_not_proposed_as_room_partition(self):
        walls = [rectangle(20, 20, 380, 30), rectangle(20, 20, 30, 280),
                 rectangle(370, 20, 380, 280), rectangle(20, 270, 150, 280),
                 rectangle(190, 270, 380, 280), rectangle(100, 20, 110, 110),
                 rectangle(20, 100, 110, 110)]
        data, rgb = source(walls)
        result, _, _ = extract_rooms(data, rgb)
        self.assertEqual(len(result["rooms"]), 1)
        self.assertEqual(result["diagnostics"]["possible_room_partitions"], [])

    def test_rejected_window_candidate_is_reported_for_review(self):
        walls = [rectangle(20, 20, 380, 30), rectangle(20, 20, 30, 280),
                 rectangle(370, 20, 380, 280), rectangle(20, 270, 380, 280)]
        data, rgb = source(walls)
        data["rejected_openings"] = [{"classification": {
            "method": "rejected_detached_thin_wall_window"}}]
        result, _, _ = extract_rooms(data, rgb)
        self.assertEqual(len(result["rooms"]), 1)
        self.assertEqual(result["diagnostics"]["rejected_openings"], 1)
        data["rejected_openings"][0]["classification"]["method"] = "user_ignored"
        data["review_decisions"] = [{"opening_id": 3, "choice": "ignore"}]
        reviewed, _, _ = extract_rooms(data, rgb)
        self.assertEqual(reviewed["review_decisions"], data["review_decisions"])
        self.assertFalse(any("изолированных тонких" in warning
                             for warning in reviewed["diagnostics"]["warnings"]))
        self.assertTrue(any("Оконные кандидаты" in warning
                            for warning in result["diagnostics"]["warnings"]))

    def test_isolated_furniture_enclosure_is_not_a_room(self):
        walls = [rectangle(20, 20, 380, 30), rectangle(20, 20, 30, 280),
                 rectangle(370, 20, 380, 280), rectangle(20, 270, 380, 280),
                 rectangle(150, 100, 186, 103), rectangle(150, 133, 186, 136),
                 rectangle(150, 100, 153, 136), rectangle(183, 100, 186, 136)]
        data, rgb = source(walls)
        result, _, _ = extract_rooms(data, rgb)
        self.assertEqual(len(result["rooms"]), 1)
        rejected = [item for pass_result in result["diagnostics"]["passes"]
                    for item in pass_result["rejected_components"]]
        self.assertTrue(any(item["reason"] == "isolated_wall_enclosure"
                            for item in rejected))
        self.assertEqual(result["diagnostics"]["isolated_wall_enclosures"], 1)
        self.assertTrue(result["diagnostics"]["warnings"])

    def test_small_room_joined_to_main_walls_is_preserved(self):
        walls = [rectangle(20, 20, 380, 30), rectangle(20, 20, 30, 280),
                 rectangle(370, 20, 380, 280), rectangle(20, 270, 380, 280),
                 rectangle(90, 20, 100, 110), rectangle(20, 100, 100, 110)]
        data, rgb = source(walls)
        result, _, _ = extract_rooms(data, rgb)
        self.assertEqual(len(result["rooms"]), 2)
        self.assertEqual(result["diagnostics"]["isolated_wall_enclosures"], 0)

    def test_furniture_line_away_from_jamb_does_not_close_passage(self):
        walls = [rectangle(20, 20, 380, 30), rectangle(20, 20, 30, 280),
                 rectangle(370, 20, 380, 280), rectangle(20, 270, 150, 280),
                 rectangle(190, 270, 380, 280)]
        data, rgb = source(walls)
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        draw.line((170, 250, 170, 210), fill="black", width=2)
        result, _, inferred = extract_rooms(data, np.asarray(image))
        self.assertEqual(result["rooms"], [])
        self.assertFalse(np.any(inferred))
        rejected = [candidate for pass_result in result["diagnostics"]["passes"]
                    for candidate in pass_result.get("rejected_leaf_gaps", [])]
        self.assertTrue(rejected)
        self.assertTrue(all(candidate["reason"] == "no_jamb_anchored_leaf" for candidate in rejected))

    def test_large_exterior_gap_without_leaf_remains_uncertain(self):
        walls = [rectangle(20, 20, 380, 30), rectangle(20, 20, 30, 280),
                 rectangle(370, 20, 380, 280), rectangle(20, 270, 150, 280),
                 rectangle(190, 270, 380, 280)]
        data, rgb = source(walls)
        result, _, inferred = extract_rooms(data, rgb)
        self.assertEqual(result["rooms"], [])
        self.assertFalse(np.any(inferred))
        self.assertFalse(result["diagnostics"]["exterior_envelope"]["accepted"])
        self.assertTrue(result["diagnostics"]["warnings"])

    def test_fragmented_exterior_envelope_is_closed_only_for_topology(self):
        walls = [rectangle(20, 20, 145, 30), rectangle(255, 20, 380, 30),
                 rectangle(20, 270, 145, 280), rectangle(255, 270, 380, 280),
                 rectangle(20, 20, 30, 115), rectangle(20, 185, 30, 280),
                 rectangle(370, 20, 380, 115), rectangle(370, 185, 380, 280)]
        data, rgb = source(walls)
        result, _, inferred = extract_rooms(data, rgb)
        self.assertEqual(len(result["rooms"]), 1)
        self.assertTrue(np.any(inferred))
        self.assertEqual(result["walls"], walls)
        envelope = result["diagnostics"]["exterior_envelope"]
        self.assertTrue(envelope["accepted"])
        self.assertEqual(envelope["reason"], "fragmented_exterior_envelope")
        self.assertGreater(envelope["inferred_pixels"], 0)
        self.assertTrue(any(run["side"] == "bottom"
                            and run["start"][0] < 200 < run["end"][0]
                            for run in envelope["inferred_boundary_runs"]))
        self.assertTrue(result["rooms"][0]["uncertain"])

    def test_missing_corner_requires_raster_support_before_rectangular_repair(self):
        wall = np.zeros((160, 200), np.uint8)
        # L-shaped exterior with a doorway in the recessed side.
        points = [(10, 10), (185, 10), (185, 145), (70, 145), (70, 105),
                  (53, 105)]
        cv2.polylines(wall, [np.array(points, np.int32)], False, 255, 5)
        cv2.polylines(wall, [np.array([(32, 105), (10, 105), (10, 10)], np.int32)], False, 255, 5)
        for mask in (wall, np.flip(wall, axis=0).copy(), wall.T.copy()):
            gray = 255 - mask
            result, additions, report = exterior_envelope_candidate(mask, mask, gray)
            self.assertEqual(report["reason"], "blank_exterior_corner")
            self.assertFalse(report["accepted"])
            self.assertFalse(np.any(additions))
            np.testing.assert_array_equal(result, mask)
            # A line present on the raster but missed by segmentation is different.
            x1, y1, x2, y2 = report["bbox"]
            cv2.rectangle(gray, (x1, y1), (x2, y2), 140, 1)
            self.assertTrue(exterior_envelope_candidate(mask, mask, gray)[2]["accepted"])

    def test_fragmented_envelope_repairs_leak_with_existing_small_room(self):
        walls = [rectangle(20, 20, 145, 30), rectangle(255, 20, 380, 30),
                 rectangle(20, 270, 145, 280), rectangle(255, 270, 380, 280),
                 rectangle(20, 20, 30, 115), rectangle(20, 185, 30, 280),
                 rectangle(370, 20, 380, 115), rectangle(370, 185, 380, 280),
                 rectangle(70, 65, 120, 70), rectangle(70, 65, 75, 115),
                 rectangle(115, 65, 120, 115), rectangle(70, 110, 120, 115)]
        data, rgb = source(walls)
        result, _, inferred = extract_rooms(data, rgb)
        phases = result["diagnostics"]["passes"]
        self.assertEqual(phases[0]["rooms"], 1)
        self.assertGreaterEqual(phases[0]["outside_fraction_in_structure"], .9)
        self.assertTrue(result["diagnostics"]["exterior_envelope"]["accepted"])
        self.assertEqual(len(result["rooms"]), 2)
        self.assertTrue(np.any(inferred))
        self.assertEqual(result["walls"], walls)

    def test_local_exterior_gap_stays_open_despite_existing_small_room(self):
        walls = [rectangle(20, 20, 380, 30), rectangle(20, 20, 30, 280),
                 rectangle(370, 20, 380, 280), rectangle(20, 270, 150, 280),
                 rectangle(190, 270, 380, 280), rectangle(70, 65, 120, 70),
                 rectangle(70, 65, 75, 115), rectangle(115, 65, 120, 115),
                 rectangle(70, 110, 120, 115)]
        data, rgb = source(walls)
        result, _, inferred = extract_rooms(data, rgb)
        self.assertEqual(len(result["rooms"]), 1)
        self.assertFalse(result["diagnostics"]["exterior_envelope"]["accepted"])
        self.assertFalse(np.any(inferred))

    def test_extended_leaf_requires_free_space_at_its_tip(self):
        barrier = np.zeros((300, 300), dtype=np.uint8)
        cv2.rectangle(barrier, (95, 20), (105, 120), 255, -1)
        cv2.rectangle(barrier, (95, 170), (105, 280), 255, -1)
        gray = np.full_like(barrier, 255)
        gray[barrier > 0] = 0
        cv2.line(gray, (100, 170), (150, 170), 0, 2)

        closures, _ = gap_candidates(barrier, gray, relaxed=True, extended=True)
        self.assertEqual(len(closures), 1)
        self.assertEqual(closures[0]["evidence"], "door_leaf")

        cv2.rectangle(barrier, (146, 166), (154, 174), 255, -1)
        closures, diagnostics = gap_candidates(barrier, gray, relaxed=True, extended=True)
        self.assertEqual(closures, [])
        self.assertTrue(diagnostics["rejected_leaf_gaps"])
        self.assertTrue(all(candidate["reason"] == "leaf_tip_touches_barrier"
                            for candidate in diagnostics["rejected_leaf_gaps"]))

    def test_partial_jamb_leaf_is_marked_for_topology_check(self):
        barrier = np.zeros((300, 300), dtype=np.uint8)
        cv2.rectangle(barrier, (95, 20), (105, 120), 255, -1)
        cv2.rectangle(barrier, (95, 170), (105, 280), 255, -1)
        gray = np.full_like(barrier, 255)
        gray[barrier > 0] = 0
        cv2.line(gray, (100, 170), (150, 170), 0, 2)
        with (patch("extract_rooms_v2.wall_jamb_support", return_value=[3, 1]),
              patch("extract_rooms_v2.diagonal_leaf_with_jambs", return_value=None)):
            closures, _ = gap_candidates(barrier, gray, relaxed=True,
                                         extended=True, wall_shapes=object())
        self.assertEqual(len(closures), 1)
        self.assertTrue(closures[0]["partial_jamb_leaf_unconfirmed"])
        self.assertEqual(closures[0]["jamb_support"], [3, 1])

        with (patch("extract_rooms_v2.wall_jamb_support", return_value=[3, 1]),
              patch("extract_rooms_v2.diagonal_leaf_with_jambs", return_value={"hinge": [100, 170]})):
            closures, _ = gap_candidates(barrier, gray, relaxed=True,
                                         extended=True, wall_shapes=object())
        self.assertEqual(len(closures), 1)
        self.assertEqual(closures[0]["evidence"], "door_leaf")
        self.assertNotIn("partial_jamb_leaf_unconfirmed", closures[0])

    def test_weak_leaf_closure_is_kept_only_when_it_separates_rooms(self):
        barrier = np.zeros((300, 400), dtype=np.uint8)
        cv2.rectangle(barrier, (20, 20), (380, 30), 255, -1)
        cv2.rectangle(barrier, (20, 270), (380, 280), 255, -1)
        cv2.rectangle(barrier, (20, 20), (30, 280), 255, -1)
        cv2.rectangle(barrier, (370, 20), (380, 280), 255, -1)
        cv2.rectangle(barrier, (195, 20), (205, 120), 255, -1)
        cv2.rectangle(barrier, (195, 180), (205, 280), 255, -1)
        weak = {"start": [200, 120], "end": [200, 180], "width": 10,
                "partial_jamb_leaf_unconfirmed": True}
        inferred = np.zeros_like(barrier)
        retained, rejected = prune_redundant_weak_closures(barrier, barrier, inferred, [weak])
        self.assertEqual(retained, [weak])
        self.assertEqual(rejected, [])

        redundant = {"start": [90, 120], "end": [90, 180], "width": 10,
                     "partial_jamb_leaf_unconfirmed": True}
        retained, rejected = prune_redundant_weak_closures(
            barrier, barrier, inferred, [weak, redundant])
        self.assertEqual(retained, [weak])
        self.assertEqual(rejected, [redundant])

    def test_line_between_stubs_only_separates_a_room_if_it_has_depth(self):
        for depth, should_keep in [(37, False), (80, True)]:
            with self.subTest(depth=depth):
                walls = np.zeros((200, 220), np.uint8)
                cv2.rectangle(walls, (10, 10), (210, 190), 255, 8)
                for x in (80, 140):
                    cv2.line(walls, (x, 10), (x, depth), 255, 8)
                line = {"start": [80, depth], "end": [140, depth],
                        "width": 12, "evidence": "raster_line"}
                retained, rejected = prune_redundant_weak_closures(
                    walls, walls, np.zeros_like(walls), [line])
                self.assertEqual(retained, [line] if should_keep else [])
                self.assertEqual(rejected, [] if should_keep else [line])

    def test_oblique_leaf_needs_arc_before_it_closes_a_room(self):
        barrier = np.zeros((400, 400), dtype=np.uint8)
        gray = np.full_like(barrier, 255)
        start, end = np.array([10., 10.]), np.array([60., 30.])
        direction = (end - start) / np.linalg.norm(end - start)
        endpoints = [{"point": start, "direction": direction, "width": 10.},
                     {"point": end, "direction": -direction, "width": 10.}]
        leaf = {"hinge": start.tolist(), "tip": [35., 60.]}
        with (patch("extract_rooms_v2.wall_endpoints", return_value=(endpoints, 10.)),
              patch("extract_rooms_v2.axis_pairs", return_value=[]),
              patch("extract_rooms_v2.classify_opening", return_value=("door", [leaf])),
              patch("extract_rooms_v2.leaf_candidates", return_value=([leaf], None, None))):
            with patch("extract_rooms_v2.leaf_and_arc", return_value=None):
                closures, diagnostics = gap_candidates(barrier, gray, relaxed=True,
                                                        wall_shapes=object())
            self.assertEqual(closures, [])
            self.assertIn("oblique_arc_not_confirmed",
                          [item["reason"] for item in diagnostics["rejected_leaf_gaps"]])
            with patch("extract_rooms_v2.leaf_and_arc", return_value={"arc_hits": 8}):
                closures, _ = gap_candidates(barrier, gray, relaxed=True,
                                             wall_shapes=object())
            self.assertEqual(len(closures), 1)
            self.assertEqual(closures[0]["evidence"], "door_leaf")

    def test_arc_less_door_marks_room_result_for_review(self):
        walls = [rectangle(20, 20, 380, 30), rectangle(20, 20, 30, 280),
                 rectangle(370, 20, 380, 280), rectangle(20, 270, 380, 280)]
        data, rgb = source(walls)
        data["doors"] = [{"outer": [[150, 270], [190, 270], [190, 280], [150, 280]],
                          "classification": {"requires_review": True}}]
        result, _, _ = extract_rooms(data, rgb)
        self.assertEqual(result["diagnostics"]["review_doors"], 1)
        self.assertTrue(any("без подтверждённой дуги" in warning
                            for warning in result["diagnostics"]["warnings"]))

    def test_topology_recovered_window_marks_room_result_for_review(self):
        walls = [rectangle(20, 20, 380, 30), rectangle(20, 20, 30, 280),
                 rectangle(370, 20, 380, 280), rectangle(20, 270, 380, 280)]
        data, rgb = source(walls)
        data["windows"] = [{"outer": [[150, 20], [190, 20], [190, 30], [150, 30]],
                            "classification": {"requires_review": True}}]
        result, _, _ = extract_rooms(data, rgb)
        self.assertEqual(result["diagnostics"]["review_windows"], 1)
        self.assertTrue(any("Окна, восстановленные" in warning
                            for warning in result["diagnostics"]["warnings"]))

    def test_l_shaped_polygon_and_missing_walls(self):
        wall = {"outer": [[20, 20], [380, 20], [380, 170], [220, 170], [220, 280], [20, 280]],
                "holes": [[[30, 30], [370, 30], [370, 160], [210, 160], [210, 270], [30, 270]]]}
        data, rgb = source([wall])
        result, _, _ = extract_rooms(data, rgb)
        self.assertEqual(len(result["rooms"]), 1)
        self.assertGreater(len(result["rooms"][0]["polygon"]), 4)
        data, rgb = source([])
        result, _, _ = extract_rooms(data, rgb)
        self.assertEqual(result["rooms"], [])
        self.assertTrue(result["diagnostics"]["warnings"])


if __name__ == "__main__":
    unittest.main()
