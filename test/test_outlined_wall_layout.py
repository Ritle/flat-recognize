import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from outlined_wall_layout import framed_bays, outlined_wall_layout
from classify_openings import classify_openings
from filled_wall_layout import separates_room_faces
from black_wall_layout import verified_network
from measured_color_layout import rectangle
from review_decisions import make_review_questions


class OutlinedWallLayoutTest(unittest.TestCase):
    def test_wide_threshold_needs_new_room_with_window_and_interior_door(self):
        mask = np.zeros((160, 240), np.uint8)
        cv2.rectangle(mask, (15, 15), (225, 145), 1, 5)
        cv2.line(mask, (120, 15), (120, 145), 1, 5)
        swing = {"hinge": [0, 0], "tip": [0, 26]}
        interior = rectangle(65, 92, 117, 123, True, raster_swing=swing)
        entrance = rectangle(44, 71, 12, 18, False, raster_swing=swing)
        window = rectangle(155, 190, 12, 18, False, glazing_rail=True)
        gate = rectangle(142, 204, 142, 148, False, source_class="measured_gate", threshold_rail_px=145)
        for item in (interior, entrance, window, gate):
            cv2.fillPoly(mask, [np.int32(item["outer"])], 0)
        # A closure without glazing evidence cannot claim a new exterior room.
        self.assertIsNone(verified_network(mask, [interior, entrance], [gate.copy()]))
        walls, bays, labels = verified_network(mask, [interior, entrance, window], [gate.copy()])
        self.assertEqual(bays[-1]["measured_clear_span_px"], [142, 204])
        self.assertEqual(walls[145, 170], 0)
        self.assertEqual(len({labels[0, 0], labels[80, 60], labels[80, 170]}), 3)

    def test_blind_gray_fill_separates_threshold_glazing_and_door(self):
        gray = np.full((180, 220), 245, np.uint8)
        mask = np.zeros_like(gray)
        cv2.rectangle(mask, (15, 15), (204, 164), 1, -1)
        mask[23:157, 23:197] = 0
        mask[23:157, 106:114] = 1
        mask[15:23, 55:90] = mask[15:23, 142:177] = mask[77:110, 106:114] = 0
        gray[mask != 0] = 107
        gray[[15, 18, 22], 55:90] = 50
        cv2.line(gray, (142, 22), (142, 56), 40)
        cv2.ellipse(gray, (142, 22), (34, 34), 0, 0, 90, 40)
        gray[77:110, 112] = 70
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        wall_polygons = [{"outer": contour.reshape(-1, 2).tolist()} for contour in contours]
        walls, bays, info = outlined_wall_layout(rgb, mask, wall_polygons)
        self.assertTrue(info["measured_wall_bands"])
        self.assertEqual(info["enclosed_regions"], 2)
        classified = classify_openings({"walls": walls, "openings": bays,
                                        "meta": {"width": 220, "height": 180, "outlined_wall_layout": info}}, rgb)
        self.assertEqual([len(classified[key]) for key in ("doors", "windows", "passages")], [1, 1, 1])
        question, = make_review_questions(classified, {}, "digest")
        self.assertIn(question["current"], question["choices"])
        # A detached room in another style must not disappear during replacement.
        completed = mask.copy()
        for bay in bays:
            cv2.fillPoly(completed, [np.int32(bay["outer"])], 1)
        detached = np.pad(mask, ((0, 0), (0, 60)))
        cv2.rectangle(detached, (225, 20), (270, 100), 1, 5)
        self.assertFalse(separates_room_faces(np.pad(completed, ((0, 0), (0, 60))), bays, detached))
        # Without the ruled threshold the wall mask alone does not establish a second room.
        rgb[77:110, 112] = 245
        self.assertIsNone(outlined_wall_layout(rgb, mask, wall_polygons))

    def test_recover_two_closed_rooms_only_when_model_leaks(self):
        gray = np.full((180, 240), 255, np.uint8)
        network = np.zeros_like(gray)
        for start, end in [
            ((12, 12), (225, 19)), ((12, 160), (225, 167)),
            ((12, 19), (19, 160)), ((218, 19), (225, 160)),
            ((115, 19), (122, 160)),
        ]:
            cv2.rectangle(gray, start, end, 235, -1)
            cv2.rectangle(gray, start, end, 60, 1)
            cv2.rectangle(network, start, end, 1, -1)
        for x in (42, 153):
            cv2.rectangle(gray, (x, 12), (x + 36, 19), 255, -1)
            cv2.rectangle(gray, (x, 12), (x + 36, 19), 140, 1)
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        leaky = network.copy()
        leaky[:20, 42:78] = leaky[:20, 153:189] = 0
        walls, frames, info = outlined_wall_layout(rgb, leaky)
        self.assertTrue(walls)
        self.assertEqual(len(frames), 2)
        self.assertEqual(info["enclosed_regions"], 2)
        self.assertIsNone(outlined_wall_layout(rgb, network))
        fragment = np.zeros_like(network)
        fragment[15, 20:35] = 1
        self.assertIsNone(outlined_wall_layout(rgb, fragment))
        rgb[gray == 60] = 255
        self.assertIsNone(outlined_wall_layout(rgb, leaky))

    def test_compound_bay_preserves_mullion_between_door_and_glazing(self):
        mask = np.zeros((160, 190), np.uint8)
        mask[30:38, 5:40] = mask[30:38, 105:150] = 1
        gray = np.full_like(mask, 255)
        gray[30, 39:106] = gray[37, 39:106] = 130
        gray[30:38, 71:73] = gray[34, 73:106] = 130
        for vertical in (False, True):
            frames = framed_bays(mask.T if vertical else mask, gray.T if vertical else gray, vertical)
            self.assertEqual([frame["glazing_rail"] for frame in frames], [False, True])
            dimension = int(vertical)
            ends = [max(p[dimension] for p in frames[0]["outer"]),
                    min(p[dimension] for p in frames[1]["outer"])]
            self.assertEqual(ends, [70.5, 72.5])
        gray[34, 39:71] = 130
        self.assertEqual(len(framed_bays(mask, gray, False)), 1)
