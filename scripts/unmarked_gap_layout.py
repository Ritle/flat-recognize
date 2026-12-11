"""Verify a network of unmarked wall gaps against ink and enclosed room faces."""

import copy

import cv2
import numpy as np

from extract_rooms_v2 import extract_rooms, known_opening_barrier, wall_mask
from reviewed_ink_layout import dark_wall_bands
from window_frame_evidence import glazing_rail_positions


def span_bounds(opening):
    points = np.asarray(opening["outer"])
    x, y = points.min(axis=0)
    xx, yy = points.max(axis=0)
    vertical = yy - y > xx - x
    bounds = (y, yy, x, xx) if vertical else (x, xx, y, yy)
    return vertical, tuple(round(float(value)) for value in bounds)


def aligned_jambs(ink, opening):
    """Distinguish a wall end from the flank of a wall crossing the sightline."""
    vertical, (start, end, low, high) = span_bounds(opening)
    field = ink.T if vertical else ink
    center = (low + high) // 2
    depth = max(2, high - low)
    if start < depth + 3 or end + depth + 3 >= field.shape[1] or not 0 <= center < len(field):
        return False
    if end - start < 5 or field[center, start + 2:end - 1].any():
        return False
    # At a free end the two wall faces are visible immediately behind the
    # jamb. At an L or T junction the continuing band starts farther back.
    def band_at(pos):
        column = field[:, pos]
        if not column[center]:
            return False
        begin = center
        while begin > 0 and column[begin - 1] and center - begin <= depth:
            begin -= 1
        last = center
        while last + 1 < len(column) and column[last + 1] and last - center <= depth:
            last += 1
        return (abs(begin - low) <= 1.5 and abs(last - high) <= 1.5
                and abs((begin + last - low - high) / 2) <= 1)

    near, continuing = [], []
    for pos, sign in ((start, -1), (end, 1)):
        if not field[center, pos + sign]:
            return False
        near.append(all(band_at(pos + sign * i) for i in (1, 2)))
        continuing.append(all(band_at(pos + sign * i) for i in range(depth + 1, depth + 4)))
    return (any(near) and any(continuing)) or all(continuing)


def face_pair(labels, opening):
    vertical, (start, end, low, high) = span_bounds(opening)
    field = labels.T if vertical else labels
    middle = (start + end) // 2
    if low < 5 or high + 5 >= len(field):
        return 0, 0
    return int(field[low - 5, middle]), int(field[high + 5, middle])


def free_labels(barrier):
    return cv2.connectedComponents((barrier == 0).astype(np.uint8))[1]


def measure_clear_span(ink, opening):
    vertical, (start, end, low, high) = span_bounds(opening)
    field = ink.T if vertical else ink
    middle = (start + end) // 2
    tolerance = max(2, (high - low) / 2)
    samples = []
    for row in range(max(0, low), min(len(field), high + 1)):
        left = np.flatnonzero(field[row, :middle])
        right = np.flatnonzero(field[row, middle:])
        if left.size and right.size:
            a, b = left[-1] + .5, middle + right[0] - .5
            if max(abs(a - start), abs(b - end)) <= tolerance:
                samples.append((a, b))
    if len(samples) < 2 or np.max(np.ptp(samples, axis=0)) > 2:
        return None
    return np.median(samples, axis=0).tolist()


def matching_room_faces(rebuilt, barrier, labels, openings):
    """Map enclosed segmentation faces bijectively to the dark-ink compartments."""
    model_labels = free_labels(barrier)
    faces = {int(model_labels[0, 0]): int(labels[0, 0])}
    for room in rebuilt["rooms"]:
        region = np.zeros(barrier.shape, np.uint8)
        cv2.fillPoly(region, [np.asarray(room["polygon"], np.int32)], 1)
        region = region.astype(bool)
        area = region.sum()
        owners = []
        for field in (model_labels, labels):
            votes = np.bincount(field[region])
            owner = int(votes.argmax())
            if not owner or votes[owner] < .90 * area:
                return False
            owners.append(owner)
        if owners[0] in faces or owners[1] in faces.values():
            return False
        faces[owners[0]] = owners[1]
    sizes = np.bincount(labels.ravel())
    if any(label and label not in faces.values() and size >= rebuilt["diagnostics"]["min_room_area"]
           for label, size in enumerate(sizes)):
        return False
    return len(faces) >= 4 and all(
        tuple(faces.get(i) for i in face_pair(model_labels, o)) == face_pair(labels, o)
        for o in openings)


def reconcile_unmarked_gaps(classified, rooms, rgb):
    proposals = classified.get("unconfirmed_openings", [])
    if not rooms.get("diagnostics", {}).get("unconfirmed_exterior_gap") or len(rooms["rooms"]) != 1:
        return None
    exterior = [o for o in proposals if o["source_class"] == "unmarked_exterior_gap"]
    if len(exterior) != 1 or classified.get("doors") or classified.get("passages"):
        return None
    gray = rgb.min(axis=2)
    model = wall_mask(classified, *gray.shape)
    ink = dark_wall_bands(gray, model != 0, [], ink_limit=100)
    interior = [o for o in proposals if o["source_class"] == "unmarked_interior_gap" and aligned_jambs(ink, o)]
    if len(interior) < 2:
        return None
    doors = exterior + interior
    windows, weak = [], []
    for w in classified["windows"]:
        vertical, (start, end, low, high) = span_bounds(w)
        raster = gray.T if vertical else gray
        if end - start < 5:
            return None
        rails = glazing_rail_positions(raster[:, start + 2:end - 1], low - 1, high + 1)
        if len(rails) >= 3 and abs(rails[0] - low) <= 2 and abs(rails[-1] - high) <= 2:
            windows.append(w)
        elif w.get("classification", {}).get("evidence") or w.get("source_class") not in ("window", "door"):
            return None
        else:
            weak.append(w)
    if not windows:
        return None
    # Use independently measured black wall bands to verify both sides of
    # each gap before rebuilding the rooms from the normal segmentation.
    labels = free_labels(known_opening_barrier(ink * 255, doors + windows))
    outside = labels[0, 0]
    for opening in doors + windows:
        a, b = face_pair(labels, opening)
        if not a or not b or a == b or ((opening in exterior) and outside not in (a, b)):
            return None
        if opening in interior and outside in (a, b):
            return None
    for w in weak:
        if face_pair(labels, w) != (outside, outside):
            return None
        vertical, (a, b, low, high) = span_bounds(w)
        field = ink.T if vertical else ink
        flank = field[max(0, low - 1):high + 2]
        if a < 4 or b + 5 > field.shape[1] or (flank[:, a - 4:a + 1].any() and flank[:, b:b + 5].any()):
            return None
    trial = copy.deepcopy(classified)
    ids = {o["id"] for o in doors}
    for opening in trial["unconfirmed_openings"]:
        if opening["id"] in ids:
            span = measure_clear_span(ink, opening)
            if span is None:
                return None
            opening["measured_clear_span_px"] = span
            opening.update(type="door", classification={"method": opening["source_class"],
                           "requires_review": True, "measured_gap_layout": True})
            trial["doors"].append(opening)
    trial["unconfirmed_openings"] = [o for o in trial["unconfirmed_openings"] if o["id"] not in ids]
    for candidate in trial["unconfirmed_openings"]:
        candidate["classification"]["requires_review"] = False
    weak_ids = {w["id"] for w in weak}
    for window in trial["windows"]:
        if window["id"] in weak_ids:
            window["topology_mask_use"] = False
            trial.setdefault("topology_only_openings", []).append(window)
    trial["windows"] = [w for w in trial["windows"] if w["id"] not in weak_ids]
    trial["openings"] = trial["windows"] + trial["doors"]
    rebuilt, barrier, inferred = extract_rooms(trial, rgb)
    if not matching_room_faces(rebuilt, barrier, labels, doors + windows):
        return None
    return trial, rebuilt, barrier, inferred, {"door_ids": sorted(ids), "exterior_line_ids": sorted(weak_ids)}
