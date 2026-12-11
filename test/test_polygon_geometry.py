import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from polygon_geometry import (
    UnsupportedRoomGeometry,
    align_window_boundaries,
    bridge_recovered_window_bays,
    build_polygon_project,
    calibrate_recovered_facade_thickness,
    extend_window_endcap_corners,
    partition_rooms,
    realign_exterior_wall_axes,
    realign_project_exterior_wall_axes,
    requires_polygons,
    straighten_shared_door_kinks,
    supported_offset_sliver,
    unsupported_boundary_evidence,
    unsupported_closure_groups,
)
from recover_windows_topology_v2 import measured_window_axis
from validate_recognition import validate_recognition
from wall_band_measurement import color_wall_widths


def source(shapes):
    walls = unary_union([p.buffer(20, join_style=2).difference(p) for p in shapes])
    polygons = [walls] if walls.geom_type == "Polygon" else list(walls.geoms)
    return {"rooms": [{"polygon": [list(p) for p in shape.exterior.coords[:-1]],
                       "bbox": list(shape.bounds)} for shape in shapes],
            "walls": [{"outer": [list(p) for p in shape.exterior.coords[:-1]],
                       "holes": [[list(p) for p in r.coords[:-1]] for r in shape.interiors]} for shape in polygons],
            "doors": [], "windows": [], "diagnostics": {}}


def template():
    return {"levels": [{"connectors": [], "segments": [{}], "areas": [{}], "elements": []}]}


class PolygonGeometryTest(unittest.TestCase):
    def test_short_collinear_join_requires_solid_footprint(self):
        long = ((0, 0), (100, 0))
        stub = ((100, 0), (108, 0))
        branch = ((100, 0), (100, 60))
        edges = [(a, b, LineString([a, b])) for a, b in (long, stub, branch)]
        walls = box(0, -10, 108, 10).union(box(96, 0, 104, 60))
        key = frozenset(stub)
        self.assertEqual(color_wall_widths(edges, walls, walls, None, None, 20)[key],
                         (20, "collinear_junction"))
        walls = walls.difference(box(104, -10, 109, 10))
        self.assertNotIn(key, color_wall_widths(edges, walls, walls, None, None, 20))

    def test_transition_requires_matching_outer_faces(self):
        for offset, expected in ((10, True), (14, False)):
            a, b = (20, 100), (20 + offset, 100)
            walls = box(0, 0, 40, 100).union(box(b[0]-10, 100, b[0]+10, 240))
            edges = [(p, q, LineString([p, q])) for p, q in
                     ((b, a), ((20, 0), a), (b, (b[0], 240)))]
            band = color_wall_widths(edges, walls, walls, None, None, 20).get(frozenset((a, b)))
            self.assertEqual(band, (20, "wall_thickness_transition") if expected else None)

    def test_wall_between_corners_requires_both_fill_faces_and_structural_support(self):
        a, b = (40, 80), (100, 80)
        edges = [(p, q, LineString([p, q])) for p, q in
                 ((b, a), (a, (40, 0)), ((100, 180), b))]
        walls = unary_union([box(20, 0, 60, 80), box(40, 64, 100, 96), box(80, 80, 120, 180)])
        gray = np.full((181, 121), 255, np.uint8)
        gray[:81, 20:61] = gray[64:97, 40:101] = gray[80:, 80:] = 150
        gray[73, 62:78] = 0  # Dimension stroke through the wall fill.
        key = frozenset((a, b))
        self.assertEqual(color_wall_widths(edges, walls, walls, gray, 150, 20)[key],
                         (32, "exposed_fill_faces"))
        missing = walls.difference(box(61, 64, 79, 78))
        self.assertNotIn(key, color_wall_widths(edges, missing, missing, gray, 150, 20))
        gray[54:64, 61:79] = 150
        self.assertNotIn(key, color_wall_widths(edges, walls, walls, gray, 150, 20))

    def test_measured_color_axes_export_stable_wall_widths(self):
        data = source([box(26, 26, 114, 114)])
        data["meta"] = {"outlined_wall_layout": {"colored_symbols": True}}
        # A 12 px wall on three sides and a stepped thickness along the top.
        wall = box(14, 14, 126, 126).difference(box(26, 26, 114, 114))
        wall = wall.union(box(60, 9, 126, 14))
        data["walls"] = [{"outer": list(wall.exterior.coords),
                          "holes": [list(r.coords) for r in wall.interiors]}]
        with patch("polygon_geometry.reviewed_room_axes", return_value=[box(20, 20, 120, 120)]):
            project, report = build_polygon_project(data, template(), scale=1.5)
        segments = project["levels"][0]["segments"]
        self.assertCountEqual([s["thickness"] for s in segments], [18, 18, 18, 20])
        for s in segments:
            self.assertEqual((s["half_width_left"], s["half_width_right"]),
                             (s["thickness"] / 2,) * 2)
        self.assertCountEqual([b["wall_uuid"] for b in report["measured_color_wall_bands"]],
                              [s["uuid"] for s in segments if s["thickness"] == 18])

    def test_unsupported_closures_group_export_edges_without_approving_geometry(self):
        rooms = {"diagnostics": {
            "temporary_closures": [
                {"start": [10, 20], "end": [30, 20], "width": 8, "evidence": "door_leaf"},
                {"start": [50, 20], "end": [70, 20], "width": 8, "evidence": "door_leaf"}],
            "opening_recovery": {"candidates": [
                {"closure_index": 0, "start": [10, 20], "end": [30, 20],
                 "width": 8, "status": "rejected",
                 "reason": "missing_wall_jamb", "jamb_support": [1, 3]},
                {"closure_index": 1, "start": [50, 20], "end": [70, 20],
                 "width": 8, "status": "recovered"}]}}}
        edges = [{"start": [10, 20], "end": [20, 20], "origin": "temporary_topology_closure",
                  "temporary_closure_index": 0},
                 {"start": [20, 20], "end": [30, 20], "origin": "temporary_topology_closure",
                  "temporary_closure_index": 0},
                 {"start": [50, 20], "end": [70, 20], "origin": "temporary_topology_closure",
                  "temporary_closure_index": 1},
                 {"start": [90, 20], "end": [100, 20], "origin": "pre_partition_unconfirmed"}]
        before = copy.deepcopy((rooms, edges))
        groups = unsupported_closure_groups(rooms, edges)
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0]["unsupported_edge_count"], 2)
        self.assertEqual(groups[0]["jamb_support"], [1, 3])
        self.assertEqual(groups[0]["bbox"], [6.0, 16.0, 34.0, 24.0])
        self.assertEqual(groups[1]["recovery_status"], "recovered")
        self.assertEqual((rooms, edges), before)

    def test_recovery_status_matches_gap_after_closure_indices_shift(self):
        rooms = {"diagnostics": {
            "temporary_closures": [
                {"start": [50, 20], "end": [70, 20], "width": 8},
                {"start": [10, 20], "end": [30, 20], "width": 8},
                {"start": [90, 20], "end": [110, 20], "width": 8}],
            "opening_recovery": {"candidates": [
                {"closure_index": 0, "start": [10, 20], "end": [30, 20],
                 "width": 8, "status": "recovered"},
                {"closure_index": 1, "start": [70, 21], "end": [50, 21],
                 "width": 8, "status": "rejected", "reason": "missing_wall_jamb"}]}}}
        edges = [{"start": closure["start"], "end": closure["end"],
                  "origin": "temporary_topology_closure", "temporary_closure_index": index}
                 for index, closure in enumerate(rooms["diagnostics"]["temporary_closures"])]
        groups = unsupported_closure_groups(rooms, edges)
        self.assertEqual([item["recovery_status"] for item in groups],
                         ["rejected", "recovered", None])
        self.assertEqual([item["recovery_closure_index"] for item in groups], [1, 0, None])

    def test_unsupported_boundary_identifies_pre_partition_gap(self):
        exported = LineString([(0, 10), (100, 10)])
        source_edge = LineString([(10, 0), (90, 0)])
        evidence = unsupported_boundary_evidence(
            exported, source_edge, Polygon(), 10)
        self.assertEqual(evidence, {
            "origin": "pre_partition_unconfirmed",
            "pre_partition_parallel_px": 80.0,
            "pre_partition_unsupported_px": 80.0})
        envelope = box(0, 0, 100, 10).boundary
        inferred = unsupported_boundary_evidence(
            exported, source_edge, Polygon(), 10, envelope)
        self.assertEqual(inferred["origin"], "inferred_exterior_envelope")
        supported = unsupported_boundary_evidence(
            exported, source_edge, box(0, -2, 100, 2), 10, envelope)
        self.assertEqual(supported["origin"], "offset_or_support_mismatch")
        unrelated = unsupported_boundary_evidence(
            exported, LineString([(0, 50), (100, 50)]), Polygon(), 10)
        self.assertEqual(unrelated["origin"], "undetermined")

    def test_realigns_only_supported_exterior_axis_without_changing_topology(self):
        nodes = [dict(uuid=uid, x=x, y=y) for uid, x, y in
                 (("a", -1000, 0), ("b", 1000, 0),
                  ("c", 1000, 1000), ("d", -1000, 1000))]
        segments = [dict(uuid=f"s{i}", start=a, end=b, thickness=20) for i, (a, b) in
                    enumerate((("a", "b"), ("b", "c"), ("c", "d"), ("d", "a")))]
        areas = [{"connectors": ["a", "b", "c", "d"], "area_value": 2_000_000}]
        wall_mask = unary_union([box(992.8, 0, 1020.8, 1000),
                                 box(-1000, -10, 1025, 10),
                                 box(-1000, 990, 1025, 1010),
                                 box(-1010, 0, -990, 1000)])
        changes = realign_exterior_wall_axes(
            nodes, segments, areas, [], [], wall_mask, 1, 0, 0, 20)
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0]["wall_uuid"], "s1")
        self.assertEqual((nodes[1]["x"], nodes[2]["x"]), (1006.8, 1006.8))
        self.assertEqual(areas[0]["area_value"], 2_006_800)
        self.assertGreater(changes[0]["band_coverage_after"],
                           changes[0]["band_coverage_before"])

        original_nodes = [dict(uuid=uid, x=x, y=y) for uid, x, y in
                          (("a", -1000, 0), ("b", 1000, 0),
                           ("c", 1000, 1000), ("d", -1000, 1000))]
        shared = areas + [{"connectors": ["c", "b", "a", "d"]}]
        self.assertEqual(realign_exterior_wall_axes(
            original_nodes, segments, shared, [], [], wall_mask, 1, 0, 0, 20), [])
        self.assertEqual(original_nodes[1]["x"], 1000)

        distant_exterior = wall_mask.union(box(3000, 0, 3020, 1000))
        self.assertEqual(realign_exterior_wall_axes(
            original_nodes, segments, areas, [], [], distant_exterior,
            1, 0, 0, 20), [])
        self.assertEqual(original_nodes[1]["x"], 1000)

        near_corner_window = {"outer": [[985, -5], [1015, -5],
                                        [1015, 5], [985, 5]]}
        self.assertEqual(realign_exterior_wall_axes(
            original_nodes, segments, areas, [], [near_corner_window],
            wall_mask, 1, 0, 0, 20), [])
        self.assertEqual(original_nodes[1]["x"], 1000)

        report = {"adapter": "polygon", "unsupported_segments": [{"reason": "gap"}],
                  "pixel_to_world": {"scale_x": 1, "scale_y": 1,
                                     "origin_x": 0, "origin_y": 0}}
        project = {"levels": [{"connectors": original_nodes,
                               "segments": segments, "areas": areas[:1]}]}
        returned, _ = realign_project_exterior_wall_axes(project, {}, report, 20)
        self.assertIs(returned, project)
        self.assertEqual(report["realigned_exterior_wall_axes"], [])
        self.assertEqual(original_nodes[1]["x"], 1000)

    def test_thick_facade_calibration_needs_external_edge_and_two_wall_flanks(self):
        nodes = [{"uuid": uid, "x": x, "y": y} for uid, x, y in
                 (("a", 0, 43), ("b", 100, 43), ("c", 100, 100), ("d", 0, 100))]
        segment = {"uuid": "top", "start": "a", "end": "b", "thickness": 20,
                   "half_width_left": 10, "half_width_right": 10}
        areas = [{"connectors": ["a", "b", "c", "d"]}]
        window = {"id": 19, "bbox": [20, 10, 80, 76], "center": [50, 43],
                  "length": 66, "orientation": "horizontal",
                  "recovery": {"method": "topology_recovered_thick_window",
                               "raster_axis_evidence": {
                                   "span": [[20, 43], [80, 43]],
                                   "extent_basis": "raster_clear_bay",
                                   "minimum_support": .95,
                                   "bay_evidence": {"start": 20, "end": 80,
                                                    "jamb_support": [.9, .9]}}}}
        walls = unary_union([box(0, 10, 20, 76), box(80, 10, 100, 76)])
        changes = calibrate_recovered_facade_thickness(
            nodes, [segment], areas, [window], walls, 1, 0, 0, 20)
        self.assertEqual(changes[0]["opening_ids"], [19])
        self.assertEqual(segment["thickness"], 66)
        self.assertEqual(segment["half_width_left"], 33)

        segment["thickness"] = 20
        shared = areas + [{"connectors": ["b", "a", "d", "c"]}]
        self.assertEqual(calibrate_recovered_facade_thickness(
            nodes, [segment], shared, [window], walls, 1, 0, 0, 20), [])
        self.assertEqual(segment["thickness"], 20)
        self.assertEqual(calibrate_recovered_facade_thickness(
            nodes, [segment], areas, [window], box(0, 10, 20, 76), 1, 0, 0, 20), [])
        nodes[0]["y"] = nodes[1]["y"] = 53
        self.assertEqual(calibrate_recovered_facade_thickness(
            nodes, [segment], areas, [window], walls, 1, 0, 0, 20), [])

    def test_short_room_endcap_extends_only_to_raster_bounded_window(self):
        gray = np.full((130, 170), 255, dtype=np.uint8)
        gray[40, 20:101] = 0
        gray[46, 20:101] = 0
        gray[10:35, 20:30] = 0
        gray[10:35, 90:100] = 0
        room = Polygon([(10, 80), (10, 400), (500, 400), (500, 80),
                        (70, 80), (65, 50), (30, 50), (28, 80)])
        window = {"id": 7, "bbox": [20, 10, 100, 60]}
        self.assertIsNotNone(measured_window_axis(gray, window))
        changed, report = extend_window_endcap_corners([room], [window], gray, 10)
        self.assertEqual(report[0]["window_id"], 7)
        self.assertEqual(report[0]["raster_span"], [[30, 43], [90, 43]])
        self.assertGreater(changed[0].area, room.area)
        self.assertTrue(changed[0].is_valid)
        self.assertEqual(list(room.exterior.coords)[5], (65, 50))

        blank, blank_report = extend_window_endcap_corners(
            [room], [window], np.full_like(gray, 255), 10)
        self.assertEqual(blank_report, [])
        self.assertEqual(blank[0], room)

        neighbor = box(75, 50, 95, 80)
        protected, protected_report = extend_window_endcap_corners(
            [room, neighbor], [window], gray, 10)
        self.assertEqual(protected_report, [])
        self.assertEqual(protected, [room, neighbor])

    def test_arc_door_straightens_only_supported_shared_degree_two_kink(self):
        points = [(0, 0), (100, 0), (100, 50), (55, 50.8), (0, 50),
                  (100, 100), (0, 100)]
        nodes = [{"uuid": f"c{i}", "x": x, "y": y, "adjacency": []}
                 for i, (x, y) in enumerate(points)]
        edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0),
                 (2, 5), (5, 6), (6, 4)]
        segments = [{"uuid": f"s{i}", "start": f"c{a}", "end": f"c{b}"}
                    for i, (a, b) in enumerate(edges)]
        areas = [{"connectors": ["c0", "c1", "c2", "c3", "c4"], "area_value": 0},
                 {"connectors": ["c4", "c3", "c2", "c5", "c6"], "area_value": 0}]
        door = {"id": 8, "outer": [[15, 45], [85, 45], [85, 55], [15, 55]],
                "length": 70, "classification": {"method": "recovered_leaf_and_arc",
                                                 "evidence": {"arc_hits": 8}}}
        original = copy.deepcopy((nodes, segments, areas))
        original_union = unary_union([Polygon([points[int(uid[1:])] for uid in area["connectors"]])
                                      for area in areas])
        changes = straighten_shared_door_kinks(nodes, segments, areas, [door],
                                                box(0, 45, 100, 55), 10, 1, 0, 0)
        self.assertEqual(changes[0]["removed_connector"], "c3")
        self.assertEqual(len(segments), len(edges) - 1)
        self.assertFalse(any(node["uuid"] == "c3" for node in nodes))
        current = {node["uuid"]: (node["x"], node["y"]) for node in nodes}
        new_shapes = [Polygon([current[uid] for uid in area["connectors"]]) for area in areas]
        self.assertLess(original_union.symmetric_difference(unary_union(new_shapes)).area, 1e-5)
        self.assertLess(new_shapes[0].intersection(new_shapes[1]).area, 1e-5)
        self.assertEqual([round(area["area_value"], 3) for area in areas],
                         [round(shape.area, 3) for shape in new_shapes])

        no_support = straighten_shared_door_kinks(
            *copy.deepcopy(original),
            [door], Polygon(), 10, 1, 0, 0)
        self.assertEqual(no_support, [])
        unsupported_door = copy.deepcopy(door)
        unsupported_door["classification"]["evidence"]["arc_hits"] = 2
        self.assertEqual(straighten_shared_door_kinks(
            *copy.deepcopy(original), [unsupported_door], box(0, 45, 100, 55),
            10, 1, 0, 0), [])
        junction_nodes, junction_segments, junction_areas = copy.deepcopy(original)
        junction_nodes.append({"uuid": "c7", "x": 55, "y": 20, "adjacency": []})
        junction_segments.append({"uuid": "s8", "start": "c3", "end": "c7"})
        self.assertEqual(straighten_shared_door_kinks(
            junction_nodes, junction_segments, junction_areas, [door],
            box(0, 45, 100, 55), 10, 1, 0, 0), [])

    def test_window_alignment_interpolates_ends_inside_long_edges(self):
        room = Polygon([(0, 0), (150, 0), (150, 20), (158, 55),
                        (150, 80), (158, 105), (150, 140), (150, 160), (0, 160)])
        window = {"outer": [[150, 40], [170, 40], [170, 120], [150, 120]]}
        walls = unary_union([box(140, 0, 170, 28), box(140, 132, 170, 160)])
        aligned, changes = align_window_boundaries([room], [window], walls, 10)
        self.assertEqual(len(changes), 1)
        self.assertGreater(room.symmetric_difference(aligned[0]).area, 100)
        self.assertTrue(aligned[0].is_valid)
        unsupported, changes = align_window_boundaries([room], [window], Polygon(), 10)
        self.assertEqual(changes, [])
        self.assertEqual(unsupported, [room])

    def test_window_alignment_handles_small_reverse_notch_but_keeps_deep_return(self):
        window = {"outer": [[100, -10], [250, -10], [250, 20], [100, 20]]}
        walls = unary_union([box(80, -20, 100, 20), box(250, -20, 270, 20)])

        def contour(reverse, depth):
            return Polygon([(0, 0), (160, 0), (160 - reverse, depth),
                            (220, depth), (221, 0), (400, 0), (400, 300), (0, 300)])

        room = contour(14, 14)
        aligned, changes = align_window_boundaries([room], [window], walls, 10)
        self.assertEqual(len(changes), 1)
        self.assertTrue(aligned[0].is_valid)
        self.assertGreater(aligned[0].area, room.area)
        for reverse, depth in ((20, 14), (14, 30)):
            returned = contour(reverse, depth)
            self.assertEqual(align_window_boundaries([returned], [window], walls, 10),
                             ([returned], []))
        self.assertEqual(align_window_boundaries([room], [window], Polygon(), 10),
                         ([room], []))

    def test_recovered_thick_window_straightens_supported_facade_only(self):
        room = Polygon([(0, 0), (80, 0), (80, 50), (320, 50),
                        (320, 0), (500, 0), (500, 350), (0, 350)])
        window = {"outer": [[100, -30], [300, -30], [300, 60], [100, 60]],
                  "recovery": {"method": "topology_recovered_thick_window"}}
        walls = box(75, -30, 325, 52)
        aligned, changes = align_window_boundaries([room], [window], walls, 10)
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0]["area_change_px2"], 12000)
        self.assertEqual(changes[0]["method"], "supported_thick_window_facade")
        self.assertEqual(changes[0]["support_fraction"], 1)
        self.assertTrue(aligned[0].is_valid)
        self.assertFalse(aligned[0].interiors)
        self.assertLess(room.difference(aligned[0]).area, 1e-5)
        unconfirmed = {**window, "recovery": {}}
        self.assertEqual(align_window_boundaries([room], [unconfirmed], walls, 10),
                         ([room], []))
        self.assertEqual(align_window_boundaries([room], [window], Polygon(), 10),
                         ([room], []))

    def test_recovered_thick_window_does_not_absorb_unsupported_room_strip(self):
        room = Polygon([(0, 0), (150, 0), (150, 50), (650, 50),
                        (650, 0), (800, 0), (800, 500), (0, 500)])
        window = {"outer": [[300, -30], [500, -30], [500, 60], [300, 60]],
                  "recovery": {"method": "topology_recovered_thick_window"}}
        thin_line = box(145, -3, 655, 3)
        aligned, changes = align_window_boundaries([room], [window], thin_line, 10)
        self.assertEqual(changes, [])
        self.assertEqual(aligned, [room])

    def test_measured_window_bay_bridges_only_supported_missing_facade_span(self):
        room = Polygon([(0, 80), (80, 80), (80, 40), (320, 40),
                        (320, 80), (800, 80), (800, 500), (0, 500)])
        opening = {"outer": [[60, -30], [340, -30], [340, 60], [60, 60]],
                   "recovery": {"method": "topology_recovered_thick_window",
                                "raster_axis_evidence": {
                                    "method": "paired_raster_rails",
                                    "span": [[60, 0], [340, 0]],
                                    "extent_basis": "raster_clear_bay",
                                    "minimum_support": 1,
                                    "bay_evidence": {"jamb_support": [1, 1]}}}}
        walls = box(45, -30, 355, 90)
        bridged, changes = bridge_recovered_window_bays([room], [opening], walls, 10)
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0]["method"], "supported_raster_window_bay")
        self.assertGreater(changes[0]["support_fraction"], .7)
        self.assertTrue(bridged[0].is_valid)
        self.assertLess(room.difference(bridged[0]).area, 1e-5)
        self.assertTrue(any(y == 10 and x <= 45 for x, y in bridged[0].exterior.coords))
        self.assertEqual(bridge_recovered_window_bays(bridged, [opening], walls, 10),
                         (bridged, []))
        unconfirmed = copy.deepcopy(opening)
        unconfirmed["recovery"]["raster_axis_evidence"]["minimum_support"] = .5
        self.assertEqual(bridge_recovered_window_bays([room], [unconfirmed], walls, 10),
                         ([room], []))
        self.assertEqual(bridge_recovered_window_bays([room], [opening], Polygon(), 10),
                         ([room], []))
        neighbor = box(100, 15, 120, 35)
        self.assertEqual(bridge_recovered_window_bays(
            [room, neighbor], [opening], walls, 10), ([room, neighbor], []))

    def test_acute_raster_corner_does_not_project_beyond_wall_offset(self):
        room = Polygon([(0, 0), (40, 0), (41, -6), (44, 1),
                        (100, 1), (100, 100), (0, 100)])
        expanded = partition_rooms([room], 10)[0]
        self.assertGreater(expanded.bounds[1], -22)
        self.assertLess(room.difference(expanded).area, 1e-5)
        self.assertEqual(partition_rooms([box(0, 0, 100, 100)], 10)[0].bounds,
                         (-10.0, -10.0, 110.0, 110.0))

    def test_window_supported_frame_kink_is_aligned_and_reported(self):
        room = Polygon([(0, 0), (150, 0), (150, 20), (158, 55), (150, 80),
                        (158, 105), (150, 140), (150, 160), (0, 160)])
        opening = {"outer": [[150, 20], [170, 20], [170, 140], [150, 140]]}
        walls = unary_union([box(140, 0, 170, 25), box(140, 135, 170, 160)])
        aligned, changes = align_window_boundaries([room], [opening], walls, 10)
        self.assertEqual(len(changes), 1)
        self.assertEqual(len(aligned[0].exterior.coords), len(room.exterior.coords) - 3)
        self.assertTrue(aligned[0].is_valid)
        self.assertLess(changes[0]["area_change_px2"], 0)

    def test_window_alignment_requires_wall_ends_and_does_not_cut_real_corner(self):
        kinked = Polygon([(0, 0), (150, 0), (150, 20), (158, 55), (150, 80),
                          (158, 105), (150, 140), (150, 160), (0, 160)])
        opening = {"outer": [[150, 20], [170, 20], [170, 140], [150, 140]]}
        aligned, changes = align_window_boundaries([kinked], [opening], Polygon(), 10)
        self.assertFalse(changes)
        self.assertEqual(aligned[0], kinked)
        corner = Polygon([(0, 0), (150, 0), (150, 60), (100, 60),
                          (100, 160), (0, 160)])
        aligned, changes = align_window_boundaries([corner], [opening],
                                                    corner.buffer(10).difference(corner), 10)
        self.assertFalse(changes)
        self.assertEqual(aligned[0], corner)

    def test_window_alignment_does_not_expand_room_into_neighbor(self):
        room = Polygon([(0, 0), (150, 0), (150, 20), (142, 55), (142, 105),
                        (150, 140), (150, 160), (0, 160)])
        neighbor = box(148, 70, 170, 90)
        opening = {"outer": [[150, 20], [170, 20], [170, 140], [150, 140]]}
        walls = unary_union([box(140, 0, 170, 25), box(140, 135, 170, 160)])
        aligned, changes = align_window_boundaries([room, neighbor], [opening], walls, 10)
        self.assertFalse(changes)
        self.assertEqual(aligned, [room, neighbor])

    def test_only_short_wall_adjacent_offset_slivers_are_supported(self):
        wall = box(0, 0, 100, 10)
        self.assertTrue(supported_offset_sliver(LineString([(40, 12), (43, 12)]), wall, 10))
        self.assertFalse(supported_offset_sliver(LineString([(40, 12), (60, 12)]), wall, 10))
        self.assertFalse(supported_offset_sliver(LineString([(40, 30), (43, 30)]), wall, 10))

    def test_l_shape_does_not_contain_neighbor(self):
        a = Polygon([(0, 0), (200, 0), (200, 80), (80, 80), (80, 200), (0, 200)])
        b = box(100, 100, 200, 200)
        data = source([a, b])
        before = copy.deepcopy(data)
        project, report = build_polygon_project(data, template())
        quality = validate_recognition(data, project, geometry=report)
        self.assertEqual(quality["errors"], [])
        self.assertEqual(quality["metrics"]["level_0_max_overlap_ratio"], 0)
        self.assertGreater(len(project["levels"][0]["areas"][0]["connectors"]), 4)
        # Match the legacy area winding in project x/y coordinates.
        points = {c["uuid"]: (c["x"], c["y"]) for c in project["levels"][0]["connectors"]}
        cycle = [points[c] for c in project["levels"][0]["areas"][0]["connectors"]]
        signed = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(cycle, cycle[1:] + cycle[:1]))
        self.assertGreater(signed, 0)
        self.assertEqual(data, before)
        self.assertTrue(requires_polygons(data["rooms"]))

    def test_shared_wall_and_t_junction_have_common_nodes(self):
        data = source([box(0, 0, 100, 100), box(120, 0, 220, 40), box(120, 60, 220, 100)])
        project, report = build_polygon_project(data, template())
        level = project["levels"][0]
        self.assertEqual(validate_recognition(data, project, geometry=report)["errors"], [])
        self.assertTrue(any(len(c["adjacency"]) == 3 for c in level["connectors"]))
        edges = [frozenset((s["start"], s["end"])) for s in level["segments"]]
        self.assertEqual(len(edges), len(set(edges)))
        self.assertTrue(set(level["areas"][0]["connectors"]) & set(level["areas"][1]["connectors"]))

    def test_diagonal_boundary_survives(self):
        data = source([Polygon([(0, 0), (120, 0), (120, 80), (80, 120), (0, 120)])])
        project, report = build_polygon_project(data, template())
        level = project["levels"][0]
        coords = {c["uuid"]: c for c in level["connectors"]}
        self.assertTrue(any(coords[s["start"]]["x"] != coords[s["end"]]["x"]
                            and coords[s["start"]]["y"] != coords[s["end"]]["y"] for s in level["segments"]))
        self.assertEqual(validate_recognition(data, project, geometry=report)["errors"], [])

    def test_temporary_closure_never_becomes_wall(self):
        data = source([box(0, 0, 100, 100)])
        gap = box(-25, 30, 1, 70)
        wall = Polygon(data["walls"][0]["outer"], data["walls"][0]["holes"]).difference(gap)
        data["walls"] = [{"outer": [list(p) for p in wall.exterior.coords[:-1]],
                          "holes": [[list(p) for p in r.coords[:-1]] for r in wall.interiors]}]
        data["diagnostics"]["temporary_closures"] = [{"start": [-10, 30], "end": [-10, 70],
                                                        "width": 20, "evidence": "raster_line"}]
        project, report = build_polygon_project(data, template())
        self.assertTrue(report["unsupported_segments"])
        self.assertTrue(any(item["origin"] == "temporary_topology_closure"
                            and item.get("temporary_closure_index") == 0
                            and item.get("temporary_closure_evidence") == "raster_line"
                            for item in report["unsupported_segments"]))
        self.assertEqual(sum(report["unsupported_origin_counts"].values()),
                         len(report["unsupported_segments"]))
        self.assertFalse(validate_recognition(data, project, geometry=report)["export_allowed"])
        # A real detected opening supplies an opening carrier, not an inferred wall.
        data["doors"] = [{"outer": [[-25, 30], [1, 30], [1, 70], [-25, 70]]}]
        _, known = build_polygon_project(data, template())
        self.assertEqual(known["unsupported_segments"], [])
        self.assertEqual(sum(known["unsupported_origin_counts"].values()), 0)

    def test_explicit_reclassified_wall_support_closes_rejected_endcap(self):
        data = source([box(0, 0, 100, 100)])
        gap = box(-25, 30, 1, 70)
        wall = Polygon(data["walls"][0]["outer"], data["walls"][0]["holes"]).difference(gap)
        data["walls"] = [{"outer": [list(p) for p in wall.exterior.coords[:-1]],
                          "holes": [[list(p) for p in r.coords[:-1]] for r in wall.interiors]}]
        data["diagnostics"]["temporary_closures"] = [
            {"start": [-10, 30], "end": [-10, 70], "width": 20}]
        _, unsupported = build_polygon_project(data, template())
        self.assertTrue(unsupported["unsupported_segments"])
        data["reclassified_wall_support"] = [{
            "outer": [[-25, 30], [1, 30], [1, 70], [-25, 70]],
            "source_opening_id": 11, "parent_window_id": 10}]
        _, supported = build_polygon_project(data, template())
        self.assertEqual(supported["unsupported_segments"], [])
        self.assertEqual(data["windows"], [])

    def test_opening_coordinate_tolerance_covers_small_closure_cap_mismatch(self):
        data = source([box(0, 0, 100, 100)])
        gap = box(-25, 30, 1, 70)
        wall = Polygon(data["walls"][0]["outer"], data["walls"][0]["holes"]).difference(gap)
        data["walls"] = [{"outer": [list(p) for p in wall.exterior.coords[:-1]],
                          "holes": [[list(p) for p in r.coords[:-1]] for r in wall.interiors]}]
        data["diagnostics"]["temporary_closures"] = [{"start": [-10, 29.5], "end": [-10, 70.5], "width": 20}]
        data["doors"] = [{"outer": [[-25, 30.5], [1, 30.5], [1, 69.5], [-25, 69.5]]}]
        _, report = build_polygon_project(data, template())
        self.assertEqual(report["unsupported_segments"], [])

    def test_opening_support_covers_sub_wall_closure_cap_mismatch(self):
        data = source([box(0, 0, 100, 100)])
        gap = box(-25, 30, 1, 70)
        wall = Polygon(data["walls"][0]["outer"], data["walls"][0]["holes"]).difference(gap)
        data["walls"] = [{"outer": [list(p) for p in wall.exterior.coords[:-1]],
                          "holes": [[list(p) for p in r.coords[:-1]] for r in wall.interiors]}]
        data["diagnostics"]["temporary_closures"] = [
            {"start": [-10, 30], "end": [-10, 70], "width": 20}]
        data["windows"] = [{"outer": [[-25, 38], [1, 38], [1, 62], [-25, 62]]}]
        _, report = build_polygon_project(data, template())
        self.assertEqual(report["unsupported_segments"], [])
        self.assertGreater(report["matched_closure_edges"], 0)
        self.assertTrue(any("сопоставлены" in item for item in report["warnings"]))

    def test_partial_opening_does_not_cover_long_unmarked_gap(self):
        data = source([box(0, 0, 100, 100)])
        gap = box(-25, 20, 1, 80)
        wall = Polygon(data["walls"][0]["outer"], data["walls"][0]["holes"]).difference(gap)
        data["walls"] = [{"outer": [list(p) for p in wall.exterior.coords[:-1]],
                          "holes": [[list(p) for p in r.coords[:-1]] for r in wall.interiors]}]
        data["diagnostics"]["temporary_closures"] = [
            {"start": [-10, 20], "end": [-10, 80], "width": 20}]
        data["windows"] = [{"outer": [[-25, 30], [1, 30], [1, 42], [-25, 42]]}]
        project, report = build_polygon_project(data, template())
        self.assertTrue(any(segment["reason"] == "temporary_closure_without_opening"
                            for segment in report["unsupported_segments"]))
        self.assertFalse(validate_recognition(data, project, geometry=report)["export_allowed"])

    def test_source_overlap_is_rejected(self):
        with self.assertRaises(ValueError):
            partition_rooms([box(0, 0, 100, 100), box(50, 50, 150, 150)], 10)

    def test_source_hole_cannot_be_flattened(self):
        shape = Polygon(box(0, 0, 100, 100).exterior, [box(40, 40, 60, 60).exterior])
        with self.assertRaises(ValueError):
            partition_rooms([shape], 10)

    def test_offset_ring_preserves_verified_column_as_a_separate_solid_wall(self):
        from internal_wall_graph import extend_project_walls
        outer = box(20, 20, 200, 200)
        recess = box(68, 65, 124, 125).union(box(120, 89, 205, 100))
        shape = outer.difference(recess)
        block = box(70, 67, 122, 123)
        data = source([outer])
        data["rooms"][0].update(polygon=list(shape.exterior.coords[:-1]))
        data["walls"].append({"outer": list(block.exterior.coords[:-1])})
        gray = np.full((230, 230), 255, np.uint8)
        gray[67:124, 70:123] = 70
        project, report = build_polygon_project(data, template(), scale=2, thickness=40, raster_gray=gray)
        project, report = extend_project_walls(project, data, report, thickness=40)
        level = project["levels"][0]
        column, = report["interior_columns"]
        segment = next(s for s in level["segments"] if s["uuid"] == column["wall_uuid"])
        connectors = {n["uuid"]: n for n in level["connectors"]}
        a, b = (connectors[segment[key]] for key in ("start", "end"))
        self.assertEqual((a["adjacency"], b["adjacency"]), ([b["uuid"]], [a["uuid"]]))
        self.assertEqual(a["x"], b["x"])
        self.assertEqual(abs(a["y"] - b["y"]), 112)
        self.assertEqual(segment["thickness"], 104)
        self.assertEqual(column["bounds_px"], list(block.bounds))
        self.assertFalse({a["uuid"], b["uuid"]}.intersection(level["areas"][0]["connectors"]))
        for missing_evidence in (None, np.full_like(gray, 255), np.zeros_like(gray)):
            with self.assertRaises(UnsupportedRoomGeometry):
                build_polygon_project(data, template(), scale=2, thickness=40, raster_gray=missing_evidence)
        data["windows"] = [{"outer": list(block.exterior.coords[:-1])}]
        with self.assertRaisesRegex(ValueError, "opening conflicts"):
            build_polygon_project(data, template(), scale=2, thickness=40, raster_gray=gray)

    def test_large_hole_created_by_offset_is_not_filled(self):
        shape = Polygon([(0, 0), (100, 0), (100, 45), (80, 45), (80, 20), (20, 20),
                         (20, 80), (80, 80), (80, 55), (100, 55), (100, 100), (0, 100)])
        with self.assertRaisesRegex(UnsupportedRoomGeometry,
                                    r"Expanded room 1.*area_px2.*bounds.*holes") as failure:
            partition_rooms([shape], 10)
        self.assertEqual(failure.exception.room_index, 0)
        self.assertTrue(failure.exception.components[0]["holes"])
        with self.assertRaises(UnsupportedRoomGeometry):
            partition_rooms([shape], 10, walls=Polygon())

    def test_buffer_void_with_little_wall_support_can_be_filled(self):
        shape = Polygon([(-1000, 0), (100, 0), (100, 45), (60, 45), (60, 20),
                         (20, 20), (20, 80), (60, 80), (60, 55), (100, 55),
                         (100, 100), (-1000, 100)])
        diagnostics = []
        result = partition_rooms([shape], 10, diagnostics, walls=Polygon())[0]
        self.assertFalse(result.interiors)
        self.assertLess(shape.difference(result).area, 1e-5)
        self.assertTrue(diagnostics)
        with self.assertRaises(UnsupportedRoomGeometry):
            partition_rooms([shape], 10, walls=box(30, 30, 50, 70))

    def test_unsupported_room_hole_is_located_in_fallback_report(self):
        shape = Polygon([(0, 0), (100, 0), (100, 45), (80, 45), (80, 20), (20, 20),
                         (20, 80), (80, 80), (80, 55), (100, 55), (100, 100), (0, 100)])
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / "source.json").write_text(json.dumps(source([shape])), encoding="utf-8")
            (directory / "template.json").write_text(json.dumps(template()), encoding="utf-8")
            Image.new("RGB", (120, 120), "white").save(directory / "source.png")
            command = [sys.executable, str(ROOT / "scripts/build_project_json.py"),
                       str(directory / "source.json"), str(directory / "template.json"),
                       "--geometry-mode", "polygon", "--output", str(directory / "project.json"),
                       "--geometry-report", str(directory / "geometry.json"),
                       "--source-image", str(directory / "source.png"),
                       "--overlay", str(directory / "overlay.png")]
            result = subprocess.run(command, capture_output=True, encoding="utf-8",
                                    env={**os.environ, "PYTHONUTF8": "1"}, check=False)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            report = json.loads((directory / "geometry.json").read_text(encoding="utf-8"))
            self.assertEqual(report["adapter"], "bbox")
            self.assertEqual(report["unsupported_room_geometry"]["room_index"], 0)
            self.assertTrue(report["unsupported_room_geometry"]["components"][0]["holes"])
            self.assertTrue((directory / "overlay.png").is_file())
            project = json.loads((directory / "project.json").read_text(encoding="utf-8"))
            self.assertFalse(validate_recognition(source([shape]), project,
                                                  geometry=report)["export_allowed"])

    def test_sub_wall_cross_section_hole_created_by_offset_is_filled(self):
        shape = Polygon([(0, 0), (100, 0), (100, 45), (64, 45), (64, 36), (36, 36),
                         (36, 64), (64, 64), (64, 55), (100, 55), (100, 100), (0, 100)])
        diagnostics = []
        result = partition_rooms([shape], 10, diagnostics)
        self.assertEqual(len(result), 1)
        self.assertFalse(result[0].interiors)
        self.assertTrue(diagnostics)

    def test_bbox_mode_selection_keeps_rectangular_baseline(self):
        self.assertFalse(requires_polygons(source([box(0, 0, 100, 100), box(120, 0, 200, 100)])["rooms"]))

    def test_opening_binding_uses_exact_transform_at_non_default_scale(self):
        original_template = json.loads((ROOT / "test/template.json").read_text(encoding="utf-8"))
        data = source([box(0, 0, 100, 100)])
        data["windows"] = [{"center": [50, -5], "outer": [[40, -10], [60, -10], [60, 0], [40, 0]],
                            "orientation": "horizontal", "length": 20}]
        data["doors"] = [{"center": [50, 105], "outer": [[40, 100], [60, 100], [60, 110], [40, 110]],
                          "orientation": "horizontal", "length": 20}]
        project, report = build_polygon_project(data, original_template, scale=2)
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            for name, value in (("source.json", data), ("project.json", project), ("geometry.json", report)):
                (directory / name).write_text(json.dumps(value), encoding="utf-8")
            command = [sys.executable, str(ROOT / "scripts/add_openings.py"), str(directory / "project.json"),
                       str(directory / "source.json"), str(directory / "source.json"), str(ROOT / "test/template.json"),
                       "--output", str(directory / "doors.json"), "--windows-output", str(directory / "windows.json"),
                       "--bindings-output", str(directory / "bindings.json"), "--geometry-report", str(directory / "geometry.json")]
            result = subprocess.run(command, capture_output=True, encoding="utf-8",
                                    env={**os.environ, "PYTHONUTF8": "1"}, check=False)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            binding = json.loads((directory / "windows.json").read_text(encoding="utf-8"))["windows"][0]
            self.assertEqual(binding["distance_to_wall_cm"], 0)
            self.assertAlmostEqual(binding["position_percent"], 50)
            transform = report["pixel_to_world"]
            self.assertEqual(binding["world_center"], [round(transform["origin_x"] + 100, 3),
                                                       round(transform["origin_y"] - 10, 3)])


if __name__ == "__main__":
    unittest.main()
