import copy
import json
import math
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from door_leaf_evidence import diagonal_leaf_with_jambs, leaf_and_arc, perpendicular_leaf_and_arc, wall_jamb_support
from window_frame_evidence import bounded_frame_bay, glazing_rail_positions
from PIL import Image, ImageDraw
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union


def opening_geometry(opening):
    pts = np.array(opening["outer"], dtype=np.float32)

    minx = float(pts[:, 0].min())
    miny = float(pts[:, 1].min())
    maxx = float(pts[:, 0].max())
    maxy = float(pts[:, 1].max())

    width = maxx - minx
    height = maxy - miny

    orientation = "horizontal" if width >= height else "vertical"
    length = max(width, height)
    thickness = min(width, height)

    return minx, miny, maxx, maxy, length, thickness, orientation


def opening_axis(opening):
    minx, miny, maxx, maxy, _, thickness, orientation = opening_geometry(opening)
    if orientation == "horizontal":
        return np.array([minx, (miny + maxy) / 2]), np.array([maxx, (miny + maxy) / 2]), thickness
    return np.array([(minx + maxx) / 2, miny]), np.array([(minx + maxx) / 2, maxy]), thickness


def structural_union(items):
    shapes = []
    for item in items:
        shape = Polygon(item.get("outer", []), item.get("holes", []))
        if not shape.is_valid:
            shape = shape.buffer(0)
        if not shape.is_empty:
            shapes.append(shape)
    return unary_union(shapes)


def detached_thin_wall_labels(items, height, width):
    """Find sizable isolated linework that is thin relative to the main walls."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for item in items:
        outer = np.rint(np.asarray(item.get("outer", []))).astype(np.int32)
        if len(outer) < 3:
            continue
        polygon_mask = np.zeros_like(mask)
        cv2.fillPoly(polygon_mask, [outer], 255)
        for hole in item.get("holes", []):
            points = np.rint(np.asarray(hole)).astype(np.int32)
            if len(points) >= 3:
                cv2.fillPoly(polygon_mask, [points], 0)
        mask |= polygon_mask
    distance = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    positive = distance[distance > 1]
    if not positive.size:
        return np.zeros_like(mask, dtype=np.int32), set()
    thickness = max(2.0, float(np.percentile(positive, 75)) * 2)
    radius = max(1, round(thickness * .125))
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                              np.ones((radius * 2 + 1,) * 2, np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (joined > 0).astype(np.uint8), connectivity=8)
    if count <= 1:
        return labels, set()
    largest = max(int(stats[index, cv2.CC_STAT_AREA]) for index in range(1, count))
    joined_distance = cv2.distanceTransform((joined > 0).astype(np.uint8), cv2.DIST_L2, 5)
    detached = {index for index in range(1, count)
                if (max(64, largest * .01) <= stats[index, cv2.CC_STAT_AREA] < largest * .05
                    and np.percentile(joined_distance[labels == index], 90) < thickness * .25)}
    return labels, detached


def weak_window_on_detached_linework(opening, walls, labels, detached):
    if opening.get("source_class") != "window" or not detached:
        return None
    start, end, width = opening_axis(opening)
    support = wall_jamb_support(start, end, width, walls)
    if min(support) >= 2:
        return None
    polygon = np.rint(np.asarray(opening["outer"])).astype(np.int32)
    neighborhood = np.zeros(labels.shape, dtype=np.uint8)
    cv2.fillPoly(neighborhood, [polygon], 255)
    neighborhood = cv2.dilate(neighborhood, np.ones((7, 7), np.uint8))
    indices, counts = np.unique(labels[neighborhood > 0], return_counts=True)
    contacts = [{"component": int(index), "pixels": int(pixels)}
                for index, pixels in zip(indices, counts)
                if index in detached and pixels >= 20]
    return {"jamb_support": support, "detached_linework": contacts} if contacts else None


def duplicate_window_edge_strips(windows):
    """Find thin segmentation strips along a wider candidate's opening span."""
    geometry = [opening_geometry(window) for window in windows]
    rejected = {}
    for thin_index, thin in enumerate(geometry):
        tx1, ty1, tx2, ty2, thin_length, thin_width, orientation = thin
        for broad_index, broad in enumerate(geometry):
            if thin_index == broad_index or thin_index in rejected:
                continue
            bx1, by1, bx2, by2, broad_length, broad_width, broad_orientation = broad
            if orientation != broad_orientation or thin_width <= 0 or thin_length > broad_length * 1.05:
                continue
            if orientation == "horizontal":
                overlap = max(0.0, min(tx2, bx2) - max(tx1, bx1))
                offset = abs((ty1 + ty2 - by1 - by2) / 2)
                end_gap = min(abs(tx1 - bx1), abs(tx2 - bx2))
            else:
                overlap = max(0.0, min(ty2, by2) - max(ty1, by1))
                offset = abs((tx1 + tx2 - bx1 - bx2) / 2)
                end_gap = min(abs(ty1 - by1), abs(ty2 - by2))
            frame = windows[broad_index].get("classification", {})
            other = windows[thin_index].get("classification", {})
            inside_frame = (frame.get("method") == "parallel_glazing_rails"
                            and (frame.get("evidence") or {}).get("frame_bbox")
                            and other.get("method") == "jamb_leaf_and_arc" and not other.get("evidence")
                            and min(tx1 - bx1, ty1 - by1, bx2 - tx2, by2 - ty2) >= -1
                            and (thin_length >= broad_length * .5
                                 or (end_gap <= 2 and thin_length >= 2 * broad_width)))
            if ((not inside_frame and thin_width > broad_width * .4)
                    or overlap < thin_length * .9 or offset > broad_width / 2 + 2):
                continue
            rejected[thin_index] = {"parent_id": windows[broad_index]["id"],
                                    "axial_overlap_ratio": round(overlap / thin_length, 3),
                                    "thickness_ratio": round(thin_width / broad_width, 3)}
    return rejected


def aligned_window_over_weak_door_arc(door, windows, walls, image_shape):
    """Find a matching window bay when a long door leaf is weakly supported."""
    evidence = door.get("classification", {}).get("evidence") or {}
    arc_hits = evidence.get("arc_hits")
    x1, y1, x2, y2, length, thickness, orientation = opening_geometry(door)
    if (not isinstance(arc_hits, int) or arc_hits <= 0 or arc_hits >= 8
            or length < min(image_shape[:2]) * .18):
        return None
    candidates = []
    for window in windows:
        a, b, c, d, other_length, other_thickness, other_orientation = opening_geometry(window)
        if (orientation != other_orientation
                or min(length, other_length) / max(length, other_length) < .75
                or min(thickness, other_thickness) / max(thickness, other_thickness) < .55):
            continue
        if min(wall_jamb_support(*opening_axis(window), walls)) < 2:
            continue
        if orientation == "vertical":
            normal_offset = abs((x1 + x2 - a - c) / 2)
            axis_gap = max(0, max(y1, b) - min(y2, d))
            axis_overlap = max(0, min(y2, d) - max(y1, b))
        else:
            normal_offset = abs((y1 + y2 - b - d) / 2)
            axis_gap = max(0, max(x1, a) - min(x2, c))
            axis_overlap = max(0, min(x2, c) - max(x1, a))
        if (normal_offset <= max(6, min(thickness, other_thickness) * .3)
                and axis_gap <= min(length, other_length) * .5
                and axis_overlap <= min(length, other_length) * .1):
            candidates.append((axis_gap, normal_offset, window.get("id")))
    if not candidates:
        return None
    gap, offset, parent_id = min(candidates)
    return {"aligned_window_id": parent_id, "axis_gap_px": round(gap, 2),
            "normal_offset_px": round(offset, 2), "weak_arc_hits": arc_hits,
            "previous_door_evidence": evidence}


def classify_opening(gray, opening):
    minx, miny, maxx, maxy, length, thickness, orientation = \
        opening_geometry(opening)

    # Ищем створку двери вокруг проёма.
    margin = int(max(20, min(100, length * 1.2)))

    x1 = max(0, int(minx - margin))
    y1 = max(0, int(miny - margin))
    x2 = min(gray.shape[1], int(maxx + margin))
    y2 = min(gray.shape[0], int(maxy + margin))

    roi = gray[y1:y2, x1:x2]

    edges = cv2.Canny(
        roi,
        50,
        150,
        apertureSize=3
    )

    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=max(12, int(length * 0.2)),
        minLineLength=max(10, int(length * 0.35)),
        maxLineGap=6
    )

    corners = [
        (minx, miny),
        (minx, maxy),
        (maxx, miny),
        (maxx, maxy),
    ]

    candidates = []

    if lines is not None:
        for line in np.asarray(lines).reshape(-1, 4):
            ax, ay, bx, by = map(float, line)

            ax += x1
            bx += x1
            ay += y1
            by += y1

            dx = bx - ax
            dy = by - ay

            line_length = math.hypot(dx, dy)

            angle = abs(
                math.degrees(
                    math.atan2(dy, dx)
                )
            ) % 180

            # Для горизонтального проёма створка вертикальная.
            if orientation == "horizontal":
                perpendicular = 60 <= angle <= 120
            else:
                # Для вертикального проёма створка горизонтальная.
                perpendicular = angle <= 30 or angle >= 150

            if not perpendicular:
                continue

            # Створка должна начинаться рядом с краем проёма.
            endpoint_distance = min(
                math.hypot(px - cx, py - cy)
                for px, py in [(ax, ay), (bx, by)]
                for cx, cy in corners
            )

            max_distance = max(
                18,
                thickness * 2.5,
                length * 0.25
            )

            if endpoint_distance > max_distance:
                continue

            # Створка примерно сопоставима по длине
            # с шириной дверного проёма.
            if not (
                length * 0.30
                <= line_length
                <= length * 1.70
            ):
                continue

            candidates.append({
                "length": round(line_length, 2),
                "angle": round(angle, 2),
                "distance": round(endpoint_distance, 2),
            })

    opening_type = "door" if candidates else "window"

    return opening_type, candidates


def classify_opening_with_leaf(gray, opening, walls):
    """Require a jamb-anchored leaf and matching swing arc for a door."""
    if opening.get("source_class") == "surveyed_door":
        return "door", {"method": "reviewed_raster_symbol"}
    if opening.get("source_class") == "measured_gate":
        return "door", {"method": "wide_exterior_threshold", "rail_px": opening["threshold_rail_px"]}
    start, end, width = opening_axis(opening)
    if opening.get("source_class") == "measured_swing" and opening.get("raster_swing"):
        return "door", opening["raster_swing"]
    if opening.get("source_class") == "measured_glazing":
        return "window", None
    if opening.get("source_class") == "outlined_wall_frame":
        swing = perpendicular_leaf_and_arc(gray, start, end, width)
        if swing is not None:
            return "door", swing
    evidence = leaf_and_arc(gray, start, end, width, walls)
    if evidence is not None:
        if opening.get("source_class") in ("door", "window"):
            from reviewed_ink_layout import measured_frame_at
            glazing = measured_frame_at(gray, opening["outer"])
            if glazing is not None:
                return "window", glazing
        support = wall_jamb_support(start, end, width, walls)
        if min(support) >= 2:
            return "door", evidence | {"jamb_support": support}
        if opening.get("source_class") == "door" and max(support) >= 2:
            # A swing arc near a single jamb can also come from furniture.
            # Surface the ambiguity without changing room topology or export.
            return "window", evidence | {"jamb_support": support,
                                         "missing_jamb": True}
        evidence = None
    if evidence is None and opening.get("source_class") == "door":
        evidence = diagonal_leaf_with_jambs(gray, start, end, width, walls)
    return ("door", evidence) if evidence is not None else ("window", None)


def thin_glazing_frame(opening, gray, walls):
    """Measure a fragmented thin frame from parallel ink strokes bounded by solid jambs."""
    x0, y0, x1, y1, length, thickness, orientation = opening_geometry(opening)
    if (opening.get("source_class") not in ("window", "door") or not 3 <= thickness <= 10
            or length < max(24, 5 * thickness)):
        return None
    vertical = orientation == "vertical"
    lo, hi, bottom, top = (y0, y1, x0, x1) if vertical else (x0, x1, y0, y1)
    support = wall_jamb_support(*opening_axis(opening), walls)
    if min(support) < 2:
        if max(support) < 2:
            return None
        frame = measure_thin_frame(gray, lo, hi, bottom, top, vertical, continuous=True,
                                   truncated_end="start" if support[0] < 2 else "end")
        if frame is None:
            return None
        x, y, xx, yy = frame
        axis = (x + xx) / 2 if vertical else (y + yy) / 2
        jambs = [(axis, y - 2), (axis, yy + 2)] if vertical else [(x - 2, axis), (xx + 2, axis)]
        return frame if all(walls.covers(Point(p)) for p in jambs) else None
    contour = Polygon(opening["outer"])
    valid_contour = contour.is_valid
    if opening.get("source_class") != "window" or (valid_contour and contour.area > .65 * length * thickness):
        return None
    return measure_thin_frame(gray, lo, hi, bottom, top, vertical, continuous=not valid_contour)


def measure_thin_frame(gray, lo, hi, bottom, top, vertical, *, continuous=False, truncated_end=None):
    raster = gray.T if vertical else gray
    length = hi - lo
    rails = glazing_rail_positions(raster[:, math.ceil(lo + length * .1):int(hi - length * .1)], bottom, top)
    if len(rails) != 3 or min(np.diff(rails)) < 2:
        return None
    lower, upper = rails[0], rails[-1]
    middle_pos = round((lo + hi) / 2)
    margin = math.ceil(length * .2)
    # Include the cap itself when looking beyond a truncated detection.
    start = max(0, math.floor(lo) - margin - (3 if truncated_end == "start" else 0))
    stop = min(raster.shape[1], math.ceil(hi) + margin + 1 + (3 if truncated_end == "end" else 0))
    caps = (raster[lower+1:upper, start:stop] < 80).mean(axis=0) >= .7
    runs = np.flatnonzero(np.diff(np.r_[False, caps, False])).reshape(-1, 2) + start
    before = [end for begin, end in runs if end - begin >= 3 and end <= middle_pos]
    after = [begin for begin, end in runs if end - begin >= 3 and begin > middle_pos]
    if not before or not after:
        return None
    a, b = int(before[-1]), int(after[0])
    if max(abs(a - lo), abs(b - hi)) > margin or caps[a-start:b-start].mean() > .1:
        return None
    if truncated_end is not None:
        tail_start, tail_end = (a, math.floor(lo)) if truncated_end == "start" else (math.ceil(hi), b)
        fixed_end_shift = abs(b - hi) if truncated_end == "start" else abs(a - lo)
        if (fixed_end_shift > 2 or tail_end - tail_start < 3
                or glazing_rail_positions(raster[:, tail_start:tail_end], bottom, top) != rails):
            return None
    if continuous:
        # A pier or a blank break between neighbouring windows rules out a
        # shared frame, even when most of the combined bay contains rails.
        strip = raster[lower:upper+1, a:b]
        interrupted = (np.ptp(strip, axis=0) < 25) | caps[a-start:b-start]
        if (a > lo + 2 or b < hi - 2
                or np.any(interrupted[:-2] & interrupted[1:-1] & interrupted[2:])):
            return None
    return [lower, a, upper, b] if vertical else [a, lower, b, upper]


def opposite_frame_edges(raster, bounds, other, vertical, walls):
    """Measure one clear window bay when the model traces its two edges separately."""
    (a, b, low, high), (c, d, low2, high2) = sorted((bounds, other), key=lambda box: box[2])
    length = max(b - a, d - c)
    if (not 0 < low2 - high <= 10 or min(b, d) - max(a, c) < .8 * length
            or high2 - low > length / 3 or length < 24):
        return None
    lo, hi = round(min(a, c)), round(max(b, d))
    middle = raster[:, math.ceil(lo + .1 * length):math.floor(hi - .1 * length)]
    rails = glazing_rail_positions(middle, low, high2)
    if (len(rails) != 3 or not low - 1 <= rails[0] <= high + 1
            or not low2 - 1 <= rails[-1] <= high2 + 1):
        return None
    axis = (rails[0] + rails[-1]) / 2
    margin = math.ceil(.15 * length)
    bay = bounded_frame_bay(raster, (lo, axis), (hi, axis), rails[-1] - rails[0],
                            ((lo - margin, axis), (hi + margin, axis)))
    if bay is None:
        return None
    left, right = (point[0] for point in bay["clear_span"])
    if max(abs(left - lo), abs(right - hi)) > 3:
        return None
    for pos in (left - 2, right + 2):
        if not walls.covers(Point((axis, pos) if vertical else (pos, axis))):
            return None
    # A blank break in the ink can also be bright between the rails.
    strip = raster[rails[0]:rails[-1] + 1, math.ceil(left):math.ceil(right)]
    blank = np.ptp(strip, axis=0) < 25
    if np.any(blank[:-2] & blank[1:-1] & blank[2:]):
        return None
    return [rails[0], left, rails[-1], right] if vertical else [left, rails[0], right, rails[-1]]


def split_window_frames(windows, gray, walls):
    """Pair complementary partial detections only across a single continuous raster frame."""
    starts, ends, edges = [], [], []
    for window in windows:
        classification = window["classification"]
        if (window.get("source_class") not in ("door", "window")
                or classification["method"] != "jamb_leaf_and_arc" or classification["evidence"]):
            continue
        x0, y0, x1, y1, length, depth, orientation = opening_geometry(window)
        if not 1 <= depth <= 10 or length < 2 * depth:
            continue
        vertical = orientation == "vertical"
        bounds = (y0, y1, x0, x1) if vertical else (x0, x1, y0, y1)
        edges.append((vertical, bounds, window))
        if depth < 3:
            continue
        left, right = wall_jamb_support(*opening_axis(window), walls)
        if left >= 2 and right < 2:
            starts.append((vertical, bounds, window))
        if right >= 2 and left < 2:
            ends.append((vertical, bounds, window))

    matches = []
    for (vertical, bounds, first), (other_vertical, other, second) in combinations(edges, 2):
        if vertical != other_vertical:
            continue
        frame = opposite_frame_edges(gray.T if vertical else gray, bounds, other, vertical, walls)
        if frame is not None:
            parent, fragment = sorted((first, second), key=lambda w: (-w["length"], w["id"]))
            matches.append((parent, fragment, frame, True))
    for vertical, (a, b, low, high), first in starts:
        for other_vertical, (c, d, low2, high2), second in ends:
            if (vertical != other_vertical or not a < c or not b < d
                    or max(abs(low-low2), abs(high-high2)) > 2
                    or c-b > 2 * min(high-low, high2-low2)
                    or d-a < max(24, 5 * (max(high, high2)-min(low, low2)))):
                continue
            frame = measure_thin_frame(gray, a, d, min(low, low2), max(high, high2),
                                       vertical, continuous=True)
            if frame is not None:
                matches.append((first, second, frame, False))
    uses = Counter(w["id"] for first, second, _, _ in matches for w in (first, second))
    return [match for match in matches if uses[match[0]["id"]] == uses[match[1]["id"]] == 1]


def narrow_irregular_window(opening, gray, walls):
    """Refit a fragmented window mask only to a unique ruled strip between solid jambs."""
    x0, y0, x1, y1, length, thickness, orientation = opening_geometry(opening)
    frame = thin_glazing_frame(opening, gray, walls)
    if frame is not None:
        set_ruled_window_bounds(opening, frame, measured_rails=True)
        return
    if (opening.get("source_class") != "window" or thickness < 16 or length < 35
            or thickness > length / 2 or thickness < length / 5
            or Polygon(opening["outer"]).area > length * thickness * .55):
        return
    vertical = orientation == "vertical"
    raster = gray.T if vertical else gray
    lo, hi, bottom, top = (y0, y1, x0, x1) if vertical else (x0, x1, y0, y1)
    left, right = max(0, int(lo - .22 * length)), min(raster.shape[1], math.ceil(hi + .22 * length))
    mid = round((lo + hi) / 2)
    runs = []
    for pos in range(max(0, int(bottom) - 2), min(raster.shape[0], math.ceil(top) + 3)):
        row = raster[pos]
        before, after = np.flatnonzero(row[left:mid] < 150), np.flatnonzero(row[mid:right] < 150)
        if not len(before) or not len(after):
            continue
        a, b = left + int(before[-1]) + 1, mid + int(after[0])
        if (max(abs(a - lo), abs(b - hi)) > length * .2 or min(b, hi) - max(a, lo) < length * .8
                or a < 3 or b + 3 > len(row) or max(row[a-3:a].max(), row[b:b+3].max()) >= 150):
            continue
        if (runs and pos == runs[-1][-1][0] + 1
                and max(abs(a - runs[-1][0][1]), abs(b - runs[-1][0][2])) <= 2):
            runs[-1].append((pos, a, b))
        else:
            runs.append([(pos, a, b)])
    bays = []
    for run in runs:
        if not 4 <= len(run) <= thickness * .45:
            continue
        low, high = run[0][0], run[-1][0]
        a, b = (int(v) for v in np.median(np.array(run)[:, 1:], axis=0))
        strip = raster[low:high + 1, a + 2:b - 2].astype(float)
        # A light slit bounded by continuous darker lines distinguishes frames from plain gaps.
        slits = (strip[1:-1] > 225) & (strip[1:-1] - np.maximum(strip[:-2], strip[2:]) >= 8)
        if not np.any(slits.mean(axis=1) >= .8):
            continue
        center = (low + high) / 2
        jambs = [(center, a - 2), (center, b + 2)] if vertical else [(a - 2, center), (b + 2, center)]
        if all(walls.covers(Point(p)) for p in jambs):
            bays.append([low, a, high, b] if vertical else [a, low, b, high])
    if len(bays) == 1:
        set_ruled_window_bounds(opening, bays[0])


def set_ruled_window_bounds(opening, frame, *, measured_rails=False):
    x0, y0, x1, y1 = frame
    opening["classification"].update(method="ruled_window_between_jambs", requires_review=True,
                                     evidence={"source_outer": opening["outer"], "frame_bbox": frame})
    if measured_rails:
        opening["classification"].update(method="parallel_glazing_rails", requires_review=False)
        opening["classification"]["evidence"]["glazing_rail"] = True
    span, depth = sorted((x1 - x0, y1 - y0), reverse=True)
    opening.update(outer=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]], bbox=frame, holes=[],
                   center=[(x0 + x1) / 2, (y0 + y1) / 2], length=span,
                   thickness=depth, aspect_ratio=round(span / depth, 2))


def classify_openings(data, rgb):
    height, width = rgb.shape[:2]
    meta = data.get("meta", {})
    if (meta.get("width"), meta.get("height")) != (width, height):
        raise ValueError("Opening coordinates must refer to the original raster dimensions")
    source = data.get("openings")
    if source is None:
        source = data.get("doors", []) + data.get("windows", []) + data.get("passages", [])
    openings = copy.deepcopy(source)
    # The darkest RGB channel preserves colored architectural ink better than
    # luminance conversion and matches topology/recovery door evidence.
    gray = rgb.min(axis=2)
    walls = structural_union(data.get("walls", []))
    wall_labels, detached = detached_thin_wall_labels(data.get("walls", []), height, width)
    doors, windows, passages, accepted, rejected = [], [], [], [], []
    for index, opening in enumerate(openings):
        if opening.get("source_class") == "measured_interior_passage":
            opening.update(id=index, type="open_passage", classification={
                "method": "interior_threshold_between_jambs", "requires_review": True})
            passages.append(opening)
            accepted.append(opening)
            continue
        opening_type, evidence = classify_opening_with_leaf(gray, opening, walls)
        opening["id"] = index
        opening["type"] = opening_type
        _, _, _, _, length, thickness, orientation = opening_geometry(opening)
        opening["orientation"] = orientation
        opening["length"] = round(length, 2)
        opening["thickness"] = round(thickness, 2)
        fallback = (opening_type == "door" and evidence is not None
                    and evidence.get("arc_confirmed") is False)
        missing_jamb = (opening_type == "window" and evidence is not None
                        and evidence.get("missing_jamb") is True)
        opening["classification"] = {
            "method": ("source_door_two_jamb_diagonal_leaf" if fallback else
                       "door_arc_missing_jamb" if missing_jamb else "jamb_leaf_and_arc"),
            "confirmed": opening_type == "door" and evidence is not None,
            "requires_review": fallback or missing_jamb or (
                opening.get("source_class") == "outlined_wall_frame" and opening_type == "window"
                and not opening.get("glazing_rail")),
            "evidence": evidence,
            "source_class": opening.get("source_class"),
        }
        if opening.get("source_class") == "measured_glazing":
            opening["classification"].update(method="parallel_glazing_rails",
                                             evidence={"glazing_rail": True})
        elif evidence and evidence.get("method") == "four_glazing_rails":
            opening["classification"]["method"] = "parallel_glazing_rails"
        elif opening.get("source_class") == "measured_swing" and evidence:
            opening["classification"]["method"] = ("measured_leaf_and_arc"
                if (meta.get("outlined_wall_layout") or {}).get("measured_wall_bands") else "colored_leaf_and_arc")
        elif opening.get("source_class") == "surveyed_door":
            opening["classification"]["method"] = "reviewed_raster_symbol"
        elif opening.get("source_class") == "measured_gate":
            opening["classification"].update(method="wide_exterior_threshold", confirmed=False, requires_review=True)
        rejection = (weak_window_on_detached_linework(opening, walls, wall_labels, detached)
                     if opening_type == "window" else None)
        if rejection:
            opening["classification"].update(
                method="rejected_detached_thin_wall_window", rejection=rejection)
            rejected.append(opening)
            continue
        if opening_type == "window" and evidence is None:
            narrow_irregular_window(opening, gray, walls)
        (doors if opening_type == "door" else windows).append(opening)
        accepted.append(opening)
    reclassified = set()
    reference_windows = tuple(windows)
    for door in doors:
        alignment = aligned_window_over_weak_door_arc(
            door, reference_windows, walls, rgb.shape)
        if alignment is None:
            continue
        door["type"] = "window"
        door["classification"] = {
            "method": "aligned_window_over_weak_door_arc", "confirmed": False,
            "requires_review": True, "evidence": alignment,
            "source_class": door.get("source_class"),
        }
        windows.append(door)
        reclassified.add(door["id"])
    doors = [door for door in doors if door["id"] not in reclassified]
    absorbed = set()
    for first, second, frame, opposite_edges in split_window_frames(windows, gray, walls):
        if opposite_edges:
            first["barrier_contours"] = [first["outer"], second["outer"]]
        set_ruled_window_bounds(first, frame, measured_rails=True)
        first["classification"]["evidence"]["fragment_ids"] = [first["id"], second["id"]]
        second["classification"].update(method="merged_window_fragment", rejection={"parent_id": first["id"]})
        rejected.append(second)
        absorbed.add(second["id"])
    if absorbed:
        windows = [window for window in windows if window["id"] not in absorbed]
        accepted = [item for item in accepted if item["id"] not in absorbed]
    duplicate_strips = duplicate_window_edge_strips(windows)
    if duplicate_strips:
        duplicate_ids = set()
        for index, evidence in duplicate_strips.items():
            window = windows[index]
            duplicate_ids.add(window["id"])
            window["classification"].update(
                method="rejected_duplicate_window_edge_strip", rejection=evidence)
            rejected.append(window)
        windows = [window for window in windows if window["id"] not in duplicate_ids]
        accepted = [opening for opening in accepted if opening["id"] not in duplicate_ids]
    return {
        "meta": copy.deepcopy(meta),
        "walls": copy.deepcopy(data.get("walls", [])),
        "doors": doors,
        "windows": windows,
        **({"passages": passages} if passages else {}),
        "openings": accepted,
        "rejected_openings": rejected,
    }


def main():
    if len(sys.argv) != 3:
        print(
            "Usage: python scripts/classify_openings.py "
            "image.jpg result.json"
        )
        sys.exit(1)

    image_path = Path(sys.argv[1])
    json_path = Path(sys.argv[2])

    if not image_path.exists():
        print("Image not found:", image_path)
        sys.exit(1)

    if not json_path.exists():
        print("JSON not found:", json_path)
        sys.exit(1)

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    image = Image.open(image_path).convert("RGB")
    result = classify_openings(data, np.asarray(image))
    doors, windows = result["doors"], result["windows"]
    openings = result["openings"]

    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)

    output_json = (
        output_dir /
        f"{image_path.stem}_classified.json"
    )

    with open(
        output_json,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            result,
            f,
            indent=2,
            ensure_ascii=False
        )

    # -----------------------
    # Overlay
    # -----------------------

    draw = ImageDraw.Draw(image)

    # Walls — red
    for wall in result["walls"]:
        points = [
            tuple(p)
            for p in wall["outer"]
        ]

        if len(points) >= 2:
            draw.line(
                points + [points[0]],
                fill="red",
                width=3
            )

    # Doors — green
    for opening in doors:
        points = [
            tuple(p)
            for p in opening["outer"]
        ]

        draw.line(
            points + [points[0]],
            fill="green",
            width=5
        )

    # Windows — blue
    for opening in windows:
        points = [
            tuple(p)
            for p in opening["outer"]
        ]

        draw.line(
            points + [points[0]],
            fill="blue",
            width=5
        )

    for opening in result["rejected_openings"]:
        points = [tuple(point) for point in opening["outer"]]
        draw.line(points + [points[0]], fill="orange", width=5)

    for opening in result.get("passages", []):
        points = [tuple(point) for point in opening["outer"]]
        draw.line(points + [points[0]], fill="purple", width=5)

    overlay_path = (
        output_dir /
        f"{image_path.stem}_classified_overlay.png"
    )

    image.save(overlay_path)

    print()
    print("Classification done")
    print(f"JSON:    {output_json}")
    print(f"Overlay: {overlay_path}")
    print()
    print(f"Total openings: {len(openings)}")
    print(f"Doors:          {len(doors)}")
    print(f"Windows:        {len(windows)}")
    print(f"Rejected:       {len(result['rejected_openings'])}")
    print()


if __name__ == "__main__":
    main()
