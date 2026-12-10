import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from recover_windows_topology_v2 import (eligible_candidates, preserve_rooms,
                                         raster_frame_axis, recover_windows)
from area_label_evidence import raised_unit_patch, repeated_in_room_interiors


def candidate(uid, x1, x2, thickness=24):
    return {"id": uid, "outer": [[x1, 20], [x2, 20], [x2, 20 + thickness],
                                 [x1, 20 + thickness]],
            "bbox": [x1, 20, x2, 20 + thickness], "source_class": "door",
            "reject_reason": ["too_thick"], "thickness": thickness,
            "length": x2 - x1, "aspect_ratio": (x2 - x1) / thickness,
            "wall_distance": 2}


def room(x1, y1, x2, y2):
    return {"polygon": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]}


def topology_result(rooms, outside, area):
    return {"rooms": rooms, "diagnostics": {
        "outside_fraction_in_structure": outside, "interior_area_px": area}}


class TopologyWindowRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((400, 600, 3), 255, dtype=np.uint8)
        self.prediction = {"meta": {"width": 600, "height": 400},
                           "diagnostics": {"wall_tolerance": 6, "rejected": [
                               candidate(11, 80, 160), candidate(12, 300, 380)]}}
        self.classified = {"meta": {"width": 600, "height": 400},
                           "openings": [], "doors": [], "windows": []}

    def test_detached_dimension_tick_requires_raster_evidence_and_stable_rooms(self):
        def rectangle(a, b, c, d):
            return [[a, b], [c, b], [c, d], [a, d]]

        walls = [{"outer": rectangle(45, 50, 175, 175), "holes": [rectangle(51, 56, 169, 169)]}]
        walls.extend({"outer": rectangle(x-2, 8, x+2, 14)} for x in (50, 170))
        window = {"id": 7, "bbox": [48, 13, 52, 26], "outer": rectangle(48, 13, 52, 26),
                  "source_class": "door", "type": "window",
                  "classification": {"method": "jamb_leaf_and_arc", "confirmed": False}}
        meta = {"width": 200, "height": 200}
        classified = {"meta": meta, "openings": [window], "windows": [window], "walls": walls}
        rgb = np.full((200, 200, 3), 255, dtype=np.uint8)
        rgb[8:27, 50] = 70
        rgb[8:15, 170] = 70

        def recognize():
            return recover_windows({"meta": meta}, classified, rgb)[0]

        self.assertEqual(recognize(), classified)
        rgb[11, 50:171] = 70
        result = recognize()
        self.assertFalse(result["openings"])
        self.assertFalse(result["windows"])
        self.assertEqual(result["rejected_openings"][0]["reject_reason"], ["dimension_endpoint"])
        self.assertEqual(result["rejected_openings"][0]["dimension_endpoint"]["side"], "top")
        window["classification"]["confirmed"] = True
        self.assertEqual(recognize(), classified)
        window["classification"]["confirmed"] = False
        rgb[13:27, 48] = 70  # A second parallel rail can belong to a frame.
        self.assertEqual(recognize(), classified)
        rgb[13:27, 48] = 255
        with patch("recover_windows_topology_v2.extract_rooms",
                   side_effect=[({"rooms": [room(51, 56, 169, 169)]}, None, None),
                                ({"rooms": [room(51, 56, 168, 169)]}, None, None)]):
            self.assertEqual(recognize(), classified)

    def test_unique_pair_of_raster_rails_suggests_axis_without_changing_polygon(self):
        gray = np.full((100, 160), 255, dtype=np.uint8)
        gray[20, 20:141] = 0
        gray[80, 20:141] = 0
        gray[45, 20:141] = 0
        gray[51, 20:141] = 0
        opening = {"bbox": [20, 20, 140, 80]}
        evidence = raster_frame_axis(gray, opening)
        self.assertEqual(evidence["span"], [[20, 48], [140, 48]])
        self.assertEqual(evidence["extent_basis"], "segmentation_bbox")
        self.assertEqual(evidence["rails_px"], [45, 51])
        self.assertEqual(evidence["minimum_support"], 1)

        gray[56, 20:141] = 0
        self.assertIsNone(raster_frame_axis(gray, opening))

    def test_area_unit_requires_a_raised_glyph_and_independent_interior_matches(self):
        gray = np.full((120, 200), 250, np.uint8)
        glyph = gray[85:99, 50:66]
        glyph[5:13, 1:3] = 50
        glyph[5:13, 7:9] = 50
        glyph[5:7, 1:9] = 50
        glyph[1:3, 10:15] = 50
        glyph[2:6, 13:15] = 50
        gray[30:44, 30:46] = glyph
        gray[30:44, 130:146] = glyph
        window = {"bbox": [50, 85, 67, 99], "outer": room(50, 85, 67, 99)["polygon"]}
        regions = [dict(room(x, 10, x+75, 70), id=i) for i, x in enumerate((5, 105))]
        patch = raised_unit_patch(gray, window)
        self.assertIsNotNone(patch)
        self.assertEqual([r["room_id"] for r in repeated_in_room_interiors(gray, patch, regions)], [0, 1])
        meta = {"width": 200, "height": 120}
        window.update(id=7, type="window", source_class="window",
                      classification={"method": "jamb_leaf_and_arc", "confirmed": False})
        walls = [{"outer": room(x-4, 6, x+79, 74)["polygon"], "holes": [region["polygon"]]}
                 for x, region in zip((5, 105), regions)]
        classified = {"meta": meta, "walls": walls, "openings": [window], "windows": [window]}
        result, report = recover_windows({"meta": meta}, classified, np.repeat(gray[:, :, None], 3, axis=2))
        self.assertEqual(report["rejected_area_labels"], [7])
        self.assertFalse(result["windows"])
        self.assertEqual(result["rejected_openings"][0]["reject_reason"], ["repeated_area_unit"])
        gray[30:44, 130:146] = 250
        self.assertEqual(len(repeated_in_room_interiors(gray, patch, regions)), 1)
        regions.append(dict(room(43, 82, 87, 107), id=2))
        self.assertFalse(repeated_in_room_interiors(gray, patch, regions))
        gray[98, 50:68] = 40  # A stroke traversing the bay disqualifies this as isolated text.
        self.assertIsNone(raised_unit_patch(gray, window))

    def test_clear_bay_with_two_jambs_narrows_wide_segmentation_extent(self):
        gray = np.full((100, 160), 255, dtype=np.uint8)
        gray[45, 20:141] = 0
        gray[51, 20:141] = 0
        gray[23:42, 20:40] = 0
        gray[23:42, 120:140] = 0
        opening = {"bbox": [20, 20, 140, 80]}
        evidence = raster_frame_axis(gray, opening)
        self.assertEqual(evidence["span"], [[40, 48], [120, 48]])
        self.assertEqual(evidence["extent_basis"], "raster_clear_bay")
        self.assertEqual(evidence["bay_evidence"]["side"], "before_rails")

        gray[23:42, 120:140] = 255
        evidence = raster_frame_axis(gray, opening)
        self.assertEqual(evidence["extent_basis"], "segmentation_bbox")

    def test_disagreeing_bays_do_not_claim_precise_extent(self):
        gray = np.full((100, 160), 255, dtype=np.uint8)
        gray[45, 20:141] = 0
        gray[51, 20:141] = 0
        gray[23:42, 20:40] = 0
        gray[23:42, 120:140] = 0
        gray[54:77, 20:50] = 0
        gray[54:77, 130:140] = 0
        evidence = raster_frame_axis(gray, {"bbox": [20, 20, 140, 80]})
        self.assertEqual(evidence["extent_basis"], "segmentation_bbox")

    def test_vertical_frame_axis_requires_two_long_rails(self):
        gray = np.full((160, 100), 255, dtype=np.uint8)
        opening = {"bbox": [20, 20, 80, 140]}
        gray[20:141, 45] = 0
        gray[20:141, 51] = 0
        self.assertEqual(raster_frame_axis(gray, opening)["span"],
                         [[48, 20], [48, 140]])
        gray[20:141, 51] = 255
        self.assertIsNone(raster_frame_axis(gray, opening))

    def test_vertical_clear_bay_narrows_extent(self):
        gray = np.full((160, 100), 255, dtype=np.uint8)
        gray[20:141, 45] = 0
        gray[20:141, 51] = 0
        gray[20:40, 23:42] = 0
        gray[120:140, 23:42] = 0
        evidence = raster_frame_axis(gray, {"bbox": [20, 20, 80, 140]})
        self.assertEqual(evidence["span"], [[48, 40], [48, 120]])
        self.assertEqual(evidence["extent_basis"], "raster_clear_bay")

    def test_two_windows_required_to_recover_room(self):
        small = room(50, 50, 150, 150)
        large = room(200, 50, 500, 350)
        self.rgb[29, 80:161] = 0
        self.rgb[34, 80:161] = 0

        def extract(data, _):
            count = len(data["windows"])
            result = (topology_result([small, large], .15, 100000) if count == 2
                      else topology_result([small], .45 if count == 1 else .55, 10000))
            return result, None, None

        original = copy.deepcopy(self.classified)
        with patch("recover_windows_topology_v2.extract_rooms", side_effect=extract):
            result, report = recover_windows(self.prediction, self.classified, self.rgb)
        self.assertEqual(report["recovered_windows"], 2)
        self.assertEqual(report["selected_indices"], [0, 1])
        self.assertTrue(report["requires_review"])
        self.assertEqual(len(result["windows"]), 2)
        self.assertEqual(result["windows"][0]["type"], "window")
        self.assertTrue(result["windows"][0]["classification"]["requires_review"])
        self.assertNotIn("reject_reason", result["windows"][0])
        self.assertEqual(result["windows"][0]["recovery"]["raster_axis_evidence"]["span"],
                         [[80, 31.5], [160, 31.5]])
        self.assertEqual(report["candidates"][0]["raster_axis_evidence"]["rails_px"],
                         [29, 34])
        self.assertEqual(self.classified, original)

    def test_candidate_filters_exclude_furniture_and_known_opening_overlap(self):
        self.prediction["diagnostics"]["rejected"].append(candidate(13, 420, 530, 50))
        self.classified["openings"] = [{"outer": candidate(0, 80, 160)["outer"]}]
        eligible = eligible_candidates(self.prediction, self.classified, 400, 600)
        self.assertEqual([item["id"] for item in eligible], [12])

    def test_new_room_cannot_replace_existing_room(self):
        self.assertFalse(preserve_rooms([room(10, 10, 90, 90)],
                                        [room(50, 50, 150, 150)]))

    def test_room_count_alone_is_not_enough(self):
        small = room(50, 50, 150, 150)

        def extract(data, _):
            if data["windows"]:
                return topology_result([small, room(200, 50, 500, 350)], .38, 100000), None, None
            return topology_result([small], .55, 10000), None, None

        with patch("recover_windows_topology_v2.extract_rooms", side_effect=extract):
            result, report = recover_windows(self.prediction, self.classified, self.rgb)
        self.assertEqual(result, self.classified)
        self.assertEqual(report["recovered_windows"], 0)
        self.assertEqual(report["reason"], "no_topology_preserving_improvement")

    def test_rejects_coordinate_mismatch(self):
        self.prediction["meta"]["width"] = 599
        with self.assertRaisesRegex(ValueError, "coordinates"):
            recover_windows(self.prediction, self.classified, self.rgb)


if __name__ == "__main__":
    unittest.main()
