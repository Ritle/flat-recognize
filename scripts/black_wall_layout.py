"""Read black wall ends and the drawn symbols between them on a leaky monochrome plan."""

from collections import defaultdict

import cv2
import numpy as np

from door_leaf_evidence import perpendicular_leaf_and_arc
from filled_wall_layout import jamb_bands, preserves_enclosed_rooms
from measured_color_layout import rectangle
from reviewed_ink_layout import dark_wall_bands, ruled_windows
from unmarked_gap_layout import aligned_jambs, face_pair, free_labels
from window_frame_evidence import glazing_rail_positions


def facing_ends(field):
    """Measure matching exposed ends, including a narrow pier beside a T junction."""
    runs_by_gap = defaultdict(list)
    for row, scan in enumerate(field):
        runs = np.flatnonzero(np.diff(np.r_[0, scan, 0])).reshape(-1, 2)
        for (left, start), (end, right) in zip(runs, runs[1:]):
            if 15 <= end - start <= min(field.shape) * .25:
                depth = min(start - left, right - end)
                if depth >= 3:
                    runs_by_gap[int(start - 1), int(end)].append((row, depth))
    bands = set()
    for (a, b), samples in runs_by_gap.items():
        for depth in (3, 7):
            rows = np.array([y for y, stub in samples if stub >= depth])
            for group in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1):
                if 3 <= len(group) <= min(24, (b - a) * .55):
                    bands.add((a, b, int(group[0]), int(group[-1])))
    return sorted(bands)


def symbol_between_jambs(gray, vertical, bounds):
    a, b, lo, hi = bounds
    center = (lo + hi) / 2

    def swing(left, right):
        ends = ((center, left), (center, right)) if vertical else ((left, center), (right, center))
        return perpendicular_leaf_and_arc(gray, *ends, max(3, min(hi - lo, (right - left) / 3)))

    full = swing(a, b)
    if full:
        return {"raster_swing": full}
    if b - a < 40:
        return None
    mid = (a + b) / 2
    first, second = swing(a, mid), swing(mid, b)
    normal = int(not vertical)
    if (first and second and first["jamb_index"] == 0 and second["jamb_index"] == 1
            and (first["tip"][normal] - center) * (second["tip"][normal] - center) > 0):
        return {"raster_swing": {**first, "second_leaf": second}}
    # A fixed panel beside a shorter leaf has a continuous rail extending
    # from the jamb. Measure its end before testing the remaining clear span.
    raster = gray.T if vertical else gray
    strip = raster[lo:hi + 1, a:b + 1] < 225
    edges = [{a}, {b}]
    for row in strip:
        for i, line in enumerate((row, row[::-1])):
            gaps = np.flatnonzero(~line[3:])
            length = int(gaps[0]) + 3 if gaps.size else len(line)
            if 6 <= length <= len(line) - 20:
                edges[i].add(a + length if i == 0 else b - length)
    for left in sorted(edges[0]):
        for right in sorted(edges[1]):
            if (left, right) == (a, b) or right - left < max(20, (b - a) * .32):
                continue
            partial = swing(left, right)
            if partial:
                return {"raster_swing": partial, "measured_clear_span_px": [left, right]}
    return None


def overlaps_bay(item, bays):
    (x, y), (xx, yy) = item["outer"][::2]
    for bay in bays:
        (left, top), (right, bottom) = bay["outer"][::2]
        if min(xx, right) > max(x, left) and min(yy, bottom) > max(y, top):
            return True
    return False


def measured_bays(mask, gray):
    bays = ruled_windows(mask, gray, False) + ruled_windows(mask, gray, True)
    if len(bays) < 3:
        return None
    rails = []
    for vertical in (False, True):
        field, raster = (mask.T, gray.T) if vertical else (mask, gray)
        bands = sorted(set(facing_ends(field)) | set(jamb_bands(field)),
                       key=lambda band: (band[2] - band[3], band))
        if len(bands) > 180:
            return None
        for a, b, lo, hi in bands:
            bounds = a, b, lo, hi
            item = rectangle(*bounds, vertical)
            if overlaps_bay(item, bays):
                continue
            aligned = aligned_jambs(mask, item)
            exposed = any(not field[lo-1:lo, pos:pos+1].any() and not field[hi+1:hi+2, pos:pos+1].any()
                          for pos in (a-2, b+2, a-7, b+7) if 0 <= pos < field.shape[1]
                          and field[lo:hi+1, pos].mean() >= .85)
            if not (aligned or exposed) and hi - lo > 6:
                continue
            symbol = symbol_between_jambs(gray, vertical, bounds)
            if symbol:
                bays.append(dict(item, source_class="measured_swing", **symbol))
                continue
            if not aligned:
                continue
            positions = glazing_rail_positions(raster[:, a+3:b-2], lo, hi)
            if len(positions) == 1 and lo+2 <= positions[0] <= hi-2 and b-a >= 4*(hi-lo):
                rails.append(dict(item, source_class="measured_gate", threshold_rail_px=positions[0]))
            # Sliding leaves retract into a channel between matching parallel
            # wall bands. Both bands terminate at the same pair of jambs.
            for c, d, top, bottom in bands:
                if (a, b) == (c, d) and 2 <= lo-bottom <= 8 and 2 <= bottom-top <= hi-lo:
                    bays.append(rectangle(a, b, top, hi, vertical, source_class="measured_interior_passage",
                                          interior_frame={"method": "paired_pocket_jambs"}))
                    break
    return bays, rails


def verified_network(mask, bays, rails):
    swings = [o for o in bays if o.get("raster_swing")]
    if len(swings) < 2:
        return None
    network = mask.copy()
    for item in bays:
        cv2.fillPoly(network, [np.int32(item["outer"])], 1)
    radii = [np.linalg.norm(np.subtract(o["raster_swing"]["tip"], o["raster_swing"]["hinge"]))
             for o in swings]
    for rail in rails:
        # A broad ruled exterior entrance may close a garage. Require a newly
        # enclosed room with its own doorway and measured exterior glazing.
        points = np.int32(rail["outer"])
        if overlaps_bay(rail, bays) or np.ptp(points, axis=0).max() < 2 * np.median(radii):
            continue
        before = free_labels(network)
        if face_pair(before, rail) != (before[0, 0], before[0, 0]):
            continue
        trial = network.copy()
        cv2.fillPoly(trial, [points], 1)
        labels = free_labels(trial)
        sides = set(face_pair(labels, rail))
        exterior = labels[0, 0]
        if len(sides) != 2 or 0 in sides or exterior not in sides:
            continue
        room = (sides - {exterior}).pop()
        interior_doors = [face_pair(labels, o) for o in swings]
        if (np.count_nonzero(labels == room) < mask.size * .005
                or not any(set(face_pair(labels, o)) == sides for o in bays if o.get("glazing_rail"))
                or not any(room in pair and len(set(pair)) == 2 and exterior not in pair
                           and 0 not in pair for pair in interior_doors)):
            continue
        axis = points[:, np.argmax(np.ptp(points, axis=0))]
        rail["measured_clear_span_px"] = [int(axis.min()), int(axis.max())]
        bays.append(rail)
        network = trial
    _, owners, stats, _ = cv2.connectedComponentsWithStats(network)
    main = 1 + int(stats[1:, 4].argmax())
    connected = owners == main
    if (mask[connected].sum() < .9 * mask.sum()
            or any(not connected[o["outer"][0][1], o["outer"][0][0]] for o in bays)):
        return None
    faces = free_labels(connected)
    exterior = faces[0, 0]
    for item in bays:
        a, b = face_pair(faces, item)
        if 0 in (a, b) or (a == b and (a == exterior or not item.get("raster_swing"))):
            return None
        if item.get("interior_frame") and exterior in (a, b):
            return None
    return mask * connected, bays, faces


def black_wall_layout(rgb, predicted):
    gray = rgb.min(axis=2)
    if (not predicted.any() or np.mean(np.ptp(rgb, axis=2) > 12) > .02
            or np.mean(gray[predicted != 0] < 56) < .6):
        return None
    supported = dark_wall_bands(gray, predicted, [])
    if not supported.any():
        return None
    # Include isolated piers inside the structural footprint. Only piers
    # connected to the main network by a measured symbol survive below.
    hull = np.zeros_like(supported)
    cv2.fillPoly(hull, [cv2.convexHull(cv2.findNonZero(supported))], 1)
    raw = cv2.morphologyEx((gray < 56).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(raw)
    mask = supported | ((labels != 0) & (stats[:, 4][labels] >= 24) & (hull != 0)).astype(np.uint8)
    symbols = measured_bays(mask, gray)
    result = verified_network(mask, *symbols) if symbols else None
    if result:
        walls, bays, faces = result
        if preserves_enclosed_rooms(np.pad(faces, 1, constant_values=faces[0, 0]), predicted):
            return walls, bays, 0
    return None
