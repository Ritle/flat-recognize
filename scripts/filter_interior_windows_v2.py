"""Reject weak interior windows and unsupported perpendicular endcaps.

The topology is accepted only when the room polygons survive re-extraction.
"""

import argparse
import copy
import json
from pathlib import Path

import cv2
import numpy as np
from classify_openings import opening_axis, opening_geometry, structural_union
from door_leaf_evidence import leaf_and_arc, wall_jamb_support
from extract_rooms_v2 import extract_rooms
from PIL import Image, ImageDraw
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union
from window_frame_evidence import narrow_frame_rails


def same_room_topology(before, after):
    if len(before) != len(after):
        return False
    unmatched = [Polygon(room["polygon"]) for room in after]
    for room in before:
        source = Polygon(room["polygon"])
        if not unmatched or not source.is_valid or source.area <= 0:
            return False
        scores = [source.intersection(shape).area / source.union(shape).area
                  if shape.is_valid and shape.area > 0 else 0 for shape in unmatched]
        index = int(np.argmax(scores))
        if scores[index] < .98:
            return False
        unmatched.pop(index)
    return True


def endcap_room_geometry_changes(before, after, endcaps):
    """Measure the room footprint hidden by keeping pre-filter contours."""
    if not endcaps:
        return []
    old = unary_union([Polygon(room["polygon"]) for room in before])
    new = unary_union([Polygon(room["polygon"]) for room in after])
    gained, lost = new.difference(old), old.difference(new)
    changes = []
    for endcap in endcaps:
        x0, y0, x1, y1 = endcap["bbox"]
        margin = max(6, min(x1 - x0, y1 - y0) * .5)
        region = box(x0 - margin, y0 - margin, x1 + margin, y1 + margin)
        added = gained.intersection(region).area
        removed = lost.intersection(region).area
        changes.append({"opening_id": endcap["id"], "parent_window_id": endcap["parent_id"],
                        "added_room_area_px2": round(added, 2),
                        "removed_room_area_px2": round(removed, 2),
                        "material": max(added, removed) > max(50, (x1 - x0) * (y1 - y0) * .02)})
    return changes


def same_room_across_opening(start, end, wall_width, room_shapes):
    """Find a room present on both sides along the full candidate span."""
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    axis = end - start
    length = float(np.linalg.norm(axis))
    if length < 1:
        return None
    normal = np.array([-axis[1], axis[0]]) / length
    offset = max(12, wall_width * 2)
    for room_id, shape in room_shapes:
        if all(shape.covers(Point(start + axis * fraction + normal * offset * sign))
               for fraction in (.25, .5, .75) for sign in (-1, 1)):
            return room_id
    return None


def unconfirmed_interior_frames(windows, rooms, gray, walls):
    shapes = [(room["id"], Polygon(room["polygon"])) for room in rooms
              if room.get("id") is not None and not room.get("uncertain")]
    frames = {}
    for window in windows:
        classification = window.get("classification") or {}
        if (window.get("source_class") != "door" or classification.get("method") != "jamb_leaf_and_arc"
                or classification.get("evidence") or classification.get("confirmed")):
            continue
        start, end, width = opening_axis(window)
        axis = end - start
        length = np.linalg.norm(axis)
        if length < 8 or min(wall_jamb_support(start, end, width, walls)) < 2:
            continue
        normal = np.array([-axis[1], axis[0]]) / length * max(12, 2 * width)
        sides = [[uid for uid, shape in shapes if shape.is_valid and
                  all(shape.contains(Point(start + axis*f + sign*normal)) for f in (.25, .5, .75))]
                 for sign in (-1, 1)]
        if not all(len(side) == 1 for side in sides) or sides[0] == sides[1]:
            continue
        frame = narrow_frame_rails(gray, start, end, width)
        if frame and len(frame["rail_offsets_px"]) == 2:
            frames[window["id"]] = dict(room_ids=[s[0] for s in sides], **frame)
    return frames


def perpendicular_weak_endcaps(windows, wall_shapes):
    """Reject unsupported fragments crossing a longer perpendicular window."""
    geometry = [opening_geometry(window) for window in windows]
    support = [wall_jamb_support(*opening_axis(window), wall_shapes) for window in windows]
    candidates = []
    for index, window in enumerate(windows):
        cx1, cy1, cx2, cy2, length, thickness, orientation = geometry[index]
        if support[index] != [0, 0]:
            continue
        for parent_index, parent in enumerate(windows):
            if index == parent_index:
                continue
            px1, py1, px2, py2, parent_length, parent_thickness, parent_orientation = geometry[parent_index]
            if (orientation == parent_orientation or parent_length < length * 1.2
                    or max(support[parent_index]) < 2):
                continue
            margin = max(4, parent_thickness * .2)
            if orientation == "vertical":
                aligned = px1 - margin <= (cx1 + cx2) / 2 <= px2 + margin
                crossed = min(cy2, py2) - max(cy1, py1)
            else:
                aligned = py1 - margin <= (cy1 + cy2) / 2 <= py2 + margin
                crossed = min(cx2, px2) - max(cx1, px1)
            if aligned and crossed >= max(4, min(thickness, parent_thickness) * .15):
                candidates.append({"id": window.get("id"), "bbox": window.get("bbox"),
                                   "parent_id": parent.get("id"), "jamb_support": [0, 0],
                                   "reason": "perpendicular_weak_jamb_window_endcap"})
                break
    return candidates


def parallel_weak_window_pairs(windows, wall_shapes):
    """Surface overlapping parallel candidates with incomplete jambs for review."""
    geometry = [opening_geometry(window) for window in windows]
    support = [wall_jamb_support(*opening_axis(window), wall_shapes) for window in windows]
    ambiguous = {}
    for i, first in enumerate(geometry):
        for j in range(i + 1, len(geometry)):
            second = geometry[j]
            if first[-1] != second[-1]:
                continue
            vertical = first[-1] == "vertical"
            axis = (1, 3) if vertical else (0, 2)
            transverse = (0, 2) if vertical else (1, 3)
            overlap = max(0, min(first[axis[1]], second[axis[1]])
                          - max(first[axis[0]], second[axis[0]]))
            shorter = min(first[axis[1]] - first[axis[0]],
                          second[axis[1]] - second[axis[0]])
            if shorter <= 0 or overlap / shorter < .75:
                continue
            gap = max(0, first[transverse[0]] - second[transverse[1]],
                      second[transverse[0]] - first[transverse[1]])
            if gap > max(4, min(first[-2], second[-2]) * .5):
                continue
            for index, partner in ((i, j), (j, i)):
                if min(support[index]) >= 2:
                    continue
                uid = windows[index].get("id")
                if not isinstance(uid, int):
                    continue
                ambiguous.setdefault(uid, {"id": uid, "bbox": windows[index].get("bbox"),
                                           "paired_with": [], "jamb_support": support[index],
                                           "reason": "parallel_weak_jamb_window_pair"})
                ambiguous[uid]["paired_with"].append(windows[partner].get("id"))
    return list(ambiguous.values())


def duplicate_parallel_window_layers(windows):
    """Collapse near-identical thin panes, keeping the narrower source opening."""
    geometry = [opening_geometry(window) for window in windows]
    redundant = []
    removed = set()
    priority = sorted(range(len(windows)),
                      key=lambda index: (geometry[index][-2], windows[index].get("id", index)))
    for offset, index in enumerate(priority):
        if index in removed:
            continue
        first = geometry[index]
        for other in priority[offset + 1:]:
            if other in removed:
                continue
            second = geometry[other]
            if first[-1] != second[-1] or min(first[-3], second[-3]) < 12:
                continue
            if (max(first[-2] / first[-3], second[-2] / second[-3]) > .3
                    or min(first[-3], second[-3]) / max(first[-3], second[-3]) < .85):
                continue
            vertical = first[-1] == "vertical"
            axis = (1, 3) if vertical else (0, 2)
            transverse = (0, 2) if vertical else (1, 3)
            overlap = max(0, min(first[axis[1]], second[axis[1]])
                          - max(first[axis[0]], second[axis[0]]))
            shortest = min(first[-3], second[-3])
            gap = max(0, first[transverse[0]] - second[transverse[1]],
                      second[transverse[0]] - first[transverse[1]])
            offset_normal = abs(sum(first[i] - second[i] for i in transverse) / 2)
            if (overlap / shortest < .9
                    or gap > max(4, min(first[-2], second[-2]) * .5)
                    or offset_normal > max(first[-2], second[-2]) * 1.75):
                continue
            removed.add(other)
            redundant.append({"id": windows[other].get("id"),
                              "bbox": windows[other].get("bbox"),
                              "paired_with": windows[index].get("id"),
                              "axial_overlap_ratio": round(overlap / shortest, 3),
                              "reason": "duplicate_parallel_window_layer"})
    return redundant


def one_sided_window_endcaps(windows, wall_shapes):
    """Find a thin perpendicular fragment at a confirmed long window endpoint."""
    geometry = [opening_geometry(window) for window in windows]
    support = [wall_jamb_support(*opening_axis(window), wall_shapes) for window in windows]
    candidates = []
    for index, candidate in enumerate(geometry):
        x1, y1, x2, y2, length, thickness, orientation = candidate
        if min(support[index]) != 0 or max(support[index]) < 2:
            continue
        for parent_index, parent in enumerate(geometry):
            if index == parent_index or min(support[parent_index]) < 2:
                continue
            px1, py1, px2, py2, parent_length, parent_thickness, parent_orientation = parent
            if (orientation == parent_orientation or parent_length < length * 3
                    or thickness > parent_thickness * .5):
                continue
            if orientation == "vertical":
                endpoint_gap = min(abs((x1 + x2) / 2 - px1),
                                   abs((x1 + x2) / 2 - px2))
                crossed = min(y2, py2) - max(y1, py1)
            else:
                endpoint_gap = min(abs((y1 + y2) / 2 - py1),
                                   abs((y1 + y2) / 2 - py2))
                crossed = min(x2, px2) - max(x1, px1)
            if (endpoint_gap > max(12, parent_thickness * .75)
                    or crossed < max(4, min(thickness, parent_thickness) * .15)):
                continue
            candidates.append({"id": windows[index].get("id"),
                               "bbox": windows[index].get("bbox"),
                               "paired_with": windows[parent_index].get("id"),
                               "jamb_support": support[index],
                               "endpoint_gap_px": round(endpoint_gap, 2),
                               "reason": "one_sided_window_endcap"})
            break
    return candidates


def one_sided_unconfirmed_windows(windows, wall_shapes):
    """Keep interior windows with one missing jamb available for review.

    A model label alone is not enough to confirm an unsupported window.  This
    leaves recovered and facade candidates alone; a real interior window can
    have a poorly segmented jamb, so candidates stay available for review.
    """
    candidates = []
    exterior = wall_shapes.convex_hull.boundary if not wall_shapes.is_empty else None
    for window in windows:
        classification = window.get("classification") or {}
        if (window.get("source_class") not in ("door", "window")
                or classification.get("method") not in ("jamb_leaf_and_arc",
                                                         "door_arc_missing_jamb")):
            continue
        support = wall_jamb_support(*opening_axis(window), wall_shapes)
        if min(support) == 0 and max(support) >= 2:
            # Exterior bays can lose a jamb during segmentation.  Keep those
            # candidates as windows rather than hiding a likely real facade.
            start, end, width = opening_axis(window)
            center = Point((start + end) / 2)
            if exterior is not None and exterior.distance(center) <= max(12, width * 1.5):
                continue
            candidates.append({"id": window.get("id"), "bbox": window.get("bbox"),
                               "paired_with": None, "jamb_support": support,
                               "reason": "one_sided_unconfirmed_window"})
    return candidates


def no_jamb_unconfirmed_windows(windows, wall_shapes, rooms=()):
    """Keep model-window fragments without either wall continuation for review."""
    candidates = []
    exterior = wall_shapes.convex_hull.boundary if not wall_shapes.is_empty else None
    room_faces = [Polygon(room["polygon"]) for room in rooms]
    for window in windows:
        classification = window.get("classification") or {}
        if (window.get("source_class") != "window"
                or classification.get("method") != "jamb_leaf_and_arc"):
            continue
        start, end, width = opening_axis(window)
        support = wall_jamb_support(start, end, width, wall_shapes)
        if support != [0, 0]:
            continue
        center = Point((start + end) / 2)
        # A detached label can lie on the hull of the segmentation. Keep the
        # facade exemption if a room reaches the bay or no rooms are available.
        remote = room_faces and all(face.distance(center) > max(24, 2.5 * width)
                                    for face in room_faces)
        if exterior is not None and exterior.distance(center) <= max(12, width * 1.5) and not remote:
            continue
        candidates.append({"id": window.get("id"), "bbox": window.get("bbox"),
                           "paired_with": None, "jamb_support": support,
                           "reason": "no_jamb_unconfirmed_window"})
    return candidates


def detached_interior_windows(windows, wall_shapes, rooms, gray, include_reviewed=False):
    """Question weak bays supported only by small isolated interior contours."""
    if wall_shapes.is_empty:
        return []
    components = ([wall_shapes] if wall_shapes.geom_type == "Polygon" else
                  [part for part in wall_shapes.geoms if part.geom_type == "Polygon"])
    largest = max((part.area for part in components), default=0)
    room_shapes = [(room.get("id"), Polygon(room["polygon"])) for room in rooms]
    candidates = []
    for window in windows:
        classification = window.get("classification") or {}
        if include_reviewed:
            while classification.get("method") in ("user_selected", "detached_interior_window"):
                classification = classification.get("previous") or {}
        if (window.get("recovery") or classification.get("method") != "jamb_leaf_and_arc"
                or classification.get("confirmed") or classification.get("user_confirmed")):
            continue
        start, end, width = opening_axis(window)
        support = wall_jamb_support(start, end, width, wall_shapes)
        if support != [1, 1]:
            continue
        opening = Polygon(window["outer"])
        if not opening.is_valid or opening.is_empty:
            continue
        nearby = [part for part in components if part.distance(opening) <= width * 1.5 + 3]
        area = sum(part.area for part in nearby)
        if not nearby or area >= largest * .05:
            continue
        local = unary_union([opening, *nearby])
        owner = next((uid for uid, shape in room_shapes if shape.is_valid
                      and shape.buffer(-max(6, width)).covers(local)), None)
        if owner is None or leaf_and_arc(gray, start, end, width, wall_shapes):
            continue
        candidates.append({"id": window.get("id"), "bbox": window.get("bbox"),
                           "room_id": owner, "paired_with": None, "jamb_support": support,
                           "support_area_px2": round(area, 2),
                           "largest_wall_component_area_px2": round(largest, 2),
                           "reason": "detached_interior_window"})
    return candidates


def without_windows(classified, candidates):
    result = copy.deepcopy(classified)
    reasons = {candidate["id"]: candidate["reason"] for candidate in candidates}
    removed = [window for window in result["windows"] if window.get("id") in reasons]
    result["windows"] = [window for window in result["windows"] if window.get("id") not in reasons]
    result["openings"] = [opening for opening in result["openings"]
                          if opening.get("id") not in reasons]
    for window in removed:
        window["reject_reason"] = [reasons[window["id"]]]
        result.setdefault("rejected_openings", []).append(window)
    return result


def interior_window_candidates(classified, rooms, rgb):
    height, width = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    for name, data in (("classified", classified), ("rooms", rooms)):
        meta = data.get("meta", {})
        if (meta.get("width"), meta.get("height")) != (width, height):
            raise ValueError(f"{name} coordinates must match the source raster")
    wall_shapes = structural_union(classified.get("walls", []))
    room_shapes = []
    for room in rooms.get("rooms", []):
        polygon = Polygon(room.get("polygon", []))
        if polygon.is_valid and polygon.area > 0:
            room_shapes.append((room.get("id"), polygon))
    candidates = []
    for window in classified.get("windows", []):
        _, _, _, _, _, thickness, _ = opening_geometry(window)
        point = Point(window.get("center", Polygon(window["outer"]).centroid.coords[0]))
        deep_rooms = [(room_id, round(shape.boundary.distance(point), 2))
                      for room_id, shape in room_shapes
                      if shape.covers(point) and shape.boundary.distance(point) > max(12, thickness * 2)]
        start, end, wall_width = opening_axis(window)
        across_room = same_room_across_opening(start, end, wall_width, room_shapes)
        if not deep_rooms and across_room is None:
            continue
        support = wall_jamb_support(start, end, wall_width, wall_shapes)
        if min(support) != 0 or leaf_and_arc(gray, start, end, wall_width, wall_shapes):
            continue
        reason = ("deep_interior_weak_jamb_window" if deep_rooms else
                  "same_room_both_sides_weak_jamb_window")
        candidates.append({"id": window.get("id"), "bbox": window.get("bbox"),
                         "room_id": deep_rooms[0][0] if deep_rooms else across_room,
                         "interior_distance_px": deep_rooms[0][1] if deep_rooms else None,
                         "across_distance_px": max(12, wall_width * 2) if across_room is not None else None,
                         "jamb_support": support, "door_leaf_arc": False, "reason": reason})
    return candidates, wall_shapes


def reviewed_window_report(classified, rooms, rgb):
    """Re-evaluate uncertainty after explicit choices without rejecting any choice."""
    candidates, wall_shapes = interior_window_candidates(classified, rooms, rgb)
    windows = classified.get("windows", [])
    endcaps = perpendicular_weak_endcaps(windows, wall_shapes)
    endcap_ids = {item["id"] for item in endcaps}
    across = [item for item in candidates
              if item["reason"] == "same_room_both_sides_weak_jamb_window"
              and item["id"] not in endcap_ids]
    deep = [item for item in candidates
            if item["reason"] == "deep_interior_weak_jamb_window"
            and item["id"] not in endcap_ids]
    return {"version": 4, "method": "reviewed_window_uncertainty",
            "examined_windows": len(windows), "rejected_windows": 0,
            "candidates": [], "ambiguous_windows": len(across),
            "ambiguous_candidates": across, "deep_interior_candidates": deep,
            "detached_interior_candidates": detached_interior_windows(
                windows, wall_shapes, rooms.get("rooms", []),
                cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), include_reviewed=True),
            "perpendicular_endcaps": endcaps,
            "parallel_window_candidates": parallel_weak_window_pairs(
                [window for window in windows if window.get("id") not in endcap_ids],
                wall_shapes),
            "topology_stable": None}


def filter_interior_windows(classified, rooms, rgb):
    candidates, wall_shapes = interior_window_candidates(classified, rooms, rgb)

    filtered_classified = copy.deepcopy(classified)
    filtered_rooms = copy.deepcopy(rooms)
    endcaps = perpendicular_weak_endcaps(classified.get("windows", []), wall_shapes)
    endcap_ids = {candidate["id"] for candidate in endcaps}
    report = {"version": 4, "method": "interior_and_perpendicular_endcap_filter",
              "examined_windows": len(classified.get("windows", [])),
              "rejected_windows": 0, "candidates": [], "ambiguous_windows": 0,
              "ambiguous_candidates": [], "perpendicular_endcaps": endcaps,
              "topology_stable": True}
    deep = [candidate for candidate in candidates
            if candidate["reason"] == "deep_interior_weak_jamb_window"
            and candidate["id"] not in endcap_ids]
    across = [candidate for candidate in candidates
              if candidate["reason"] == "same_room_both_sides_weak_jamb_window"
              and candidate["id"] not in endcap_ids]
    rejected = deep + endcaps
    report.update(rejected_windows=len(rejected), candidates=rejected,
                  ambiguous_windows=len(across), ambiguous_candidates=across)
    rejected_ids = {candidate["id"] for candidate in rejected}
    report["parallel_window_candidates"] = parallel_weak_window_pairs(
        [window for window in classified.get("windows", [])
         if window.get("id") not in rejected_ids],
        wall_shapes)
    if rejected:
        filtered_classified = without_windows(filtered_classified, rejected)
        rebuilt, _, _ = extract_rooms(filtered_classified, rgb)
        stable = same_room_topology(rooms.get("rooms", []), rebuilt.get("rooms", []))
        report["topology_stable"] = stable
        report.update(rooms_before=len(rooms.get("rooms", [])),
                      rooms_after=len(rebuilt.get("rooms", [])))
        if stable:
            if endcaps:
                # Endcaps are opening duplicates, not room-boundary repairs.
                # Re-extraction verifies topology, but its slightly shifted
                # contours can perturb downstream wall serialization.
                if deep:
                    baseline_classified = without_windows(classified, deep)
                    baseline_rooms, _, _ = extract_rooms(baseline_classified, rgb)
                else:
                    baseline_rooms = copy.deepcopy(rooms)
                report["endcap_geometry_preserved"] = True
                report["endcap_room_geometry_changes"] = endcap_room_geometry_changes(
                    baseline_rooms.get("rooms", []), rebuilt.get("rooms", []), endcaps)
                filtered_rooms = baseline_rooms
                ids = {candidate["id"] for candidate in endcaps}
                filtered_rooms["windows"] = [window for window in filtered_rooms["windows"]
                                             if window.get("id") not in ids]
                source_windows = {window.get("id"): window for window in classified.get("windows", [])}
                support = [{"outer": copy.deepcopy(source_windows[item["id"]]["outer"]),
                            "holes": copy.deepcopy(source_windows[item["id"]].get("holes", [])),
                            "source_opening_id": item["id"], "parent_window_id": item["parent_id"]}
                           for item in endcaps]
                filtered_rooms.setdefault("reclassified_wall_support", []).extend(support)
                report["reclassified_wall_support"] = [item["id"] for item in endcaps]
            else:
                filtered_rooms = rebuilt
        else:
            ids = {candidate["id"] for candidate in rejected}
            filtered_rooms["windows"] = [window for window in filtered_rooms["windows"]
                                         if window.get("id") not in ids]
        if "opening_recovery" in rooms.get("diagnostics", {}):
            filtered_rooms.setdefault("diagnostics", {})["opening_recovery"] = (
                rooms["diagnostics"]["opening_recovery"])
        filtered_rooms.setdefault("diagnostics", {}).setdefault("warnings", []).append(
            f"Отклонено оконных кандидатов без опоры на стены: {len(rejected)}; "
            "контуры комнат пересчитаны и требуют проверки." if report["topology_stable"] else
            f"Отклонено оконных кандидатов без опоры на стены: {len(rejected)}; "
            "повторное выделение изменило контуры комнат, экспорт заблокирован.")
    endcaps_one_sided = one_sided_window_endcaps(
        filtered_classified.get("windows", []), wall_shapes)
    endcap_ids = {item["id"] for item in endcaps_one_sided}
    duplicates = duplicate_parallel_window_layers(
        [window for window in filtered_classified.get("windows", [])
         if window.get("id") not in endcap_ids])
    already_demoted = {item["id"] for item in endcaps_one_sided + duplicates}
    one_sided = one_sided_unconfirmed_windows(
        [window for window in filtered_classified.get("windows", [])
         if window.get("id") not in already_demoted], wall_shapes)
    already_demoted.update(item["id"] for item in one_sided)
    no_jamb = no_jamb_unconfirmed_windows(
        [window for window in filtered_classified.get("windows", [])
         if window.get("id") not in already_demoted], wall_shapes, filtered_rooms.get("rooms", []))
    already_demoted.update(item["id"] for item in no_jamb)
    detached = detached_interior_windows(
        [window for window in filtered_classified.get("windows", [])
         if window.get("id") not in already_demoted], wall_shapes,
        filtered_rooms.get("rooms", []), cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    demoted = endcaps_one_sided + duplicates + one_sided + no_jamb + detached
    if demoted:
        source_windows = {window.get("id"): window
                          for window in filtered_classified["windows"]}
        filtered_classified = without_windows(filtered_classified, demoted)
        topology_only = []
        for item in demoted:
            opening = copy.deepcopy(source_windows[item["id"]])
            opening["classification"] = {
                "method": item["reason"],
                "confirmed": False, "requires_review": True, "state": "uncertain",
                "paired_with": item["paired_with"],
                "previous": opening.get("classification"),
                "source_class": opening.get("source_class"),
            }
            topology_only.append(opening)
        filtered_classified.setdefault("topology_only_openings", []).extend(topology_only)
        filtered_rooms.setdefault("topology_only_openings", []).extend(copy.deepcopy(topology_only))
        removed_ids = {item["id"] for item in demoted}
        filtered_rooms["windows"] = [window for window in filtered_rooms["windows"]
                                     if window.get("id") not in removed_ids]
        report["rejected_windows"] += len(demoted)
        report["candidates"].extend(demoted)
        report["ambiguous_candidates"] = [item for item in report["ambiguous_candidates"]
                                          if item["id"] not in removed_ids]
        report["ambiguous_windows"] = len(report["ambiguous_candidates"])
        report["parallel_window_candidates"] = parallel_weak_window_pairs(
            filtered_classified["windows"], wall_shapes)
    report["duplicate_parallel_layers"] = duplicates
    report["one_sided_window_endcaps"] = endcaps_one_sided
    report["one_sided_unconfirmed_windows"] = one_sided
    report["no_jamb_unconfirmed_windows"] = no_jamb
    report["detached_interior_windows"] = detached
    frames = unconfirmed_interior_frames(filtered_classified.get("windows", []),
        filtered_rooms.get("rooms", []), cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), wall_shapes)
    for objects in (filtered_classified.get("openings", []), filtered_classified.get("windows", []),
                    filtered_rooms.get("windows", [])):
        for item in objects:
            if item.get("id") in frames:
                item["interior_frame"] = frames[item["id"]]
                item["classification"].update(method="interior_frame_without_glazing", requires_review=True)
    filtered_rooms.setdefault("diagnostics", {})["interior_window_filter"] = report
    return filtered_classified, filtered_rooms, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("classified", type=Path)
    parser.add_argument("rooms", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    args = parser.parse_args()
    image = Image.open(args.image).convert("RGB")
    classified, rooms, report = filter_interior_windows(
        json.loads(args.classified.read_text(encoding="utf-8")),
        json.loads(args.rooms.read_text(encoding="utf-8")),
        np.asarray(image))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.image.stem
    for suffix, data in (("_interior_filtered_classified.json", classified),
                         ("_rooms_filtered.json", rooms),
                         ("_interior_windows.json", report)):
        (args.output_dir / (stem + suffix)).write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)
    for key, color in (("candidates", (255, 100, 0)),
                       ("ambiguous_candidates", (255, 0, 180))):
        for candidate in report[key]:
            bbox = candidate["bbox"]
            draw.rectangle(bbox, outline=color, width=5)
            draw.text((bbox[0], max(0, bbox[1] - 15)), str(candidate["id"]), fill=color)
    overlay.save(args.output_dir / (stem + "_interior_windows_overlay.png"))
    print(f"Interior window filter: {report['rejected_windows']} rejected, "
          f"{report['ambiguous_windows']} ambiguous; topology stable: {report['topology_stable']}")


if __name__ == "__main__":
    main()
