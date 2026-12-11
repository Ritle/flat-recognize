"""Recover a leaky orthogonal drawing from neutral wall fill and measured symbols."""

import cv2
import numpy as np

from door_leaf_evidence import perpendicular_leaf_and_arc
from measured_color_layout import rectangle
from reviewed_ink_layout import dark_wall_bands
from window_frame_evidence import glazing_rail_positions


def jamb_bands(field):
    """Track pairs of facing wall ends across adjacent rows despite JPEG edge noise."""
    active = {}
    finished = []
    for y, row in enumerate(field):
        runs = np.flatnonzero(np.diff(np.r_[0, row, 0])).reshape(-1, 2)
        following = {}
        for (left, start), (end, right) in zip(runs, runs[1:]):
            if min(start - left, right - end) < 3 or not 15 <= end - start <= min(field.shape) * .25:
                continue
            pair = int(start - 1), int(end)
            matches = [key for key in active if max(abs(key[0] - pair[0]), abs(key[1] - pair[1])) <= 3]
            group = active.pop(matches[0]) if len(matches) == 1 else []
            group.append((y, *pair))
            following[pair] = group
        finished.extend(active.values())
        active = following
    for group in finished + list(active.values()):
        low, high = group[0][0], group[-1][0]
        start, end = map(int, np.rint(np.median(np.asarray(group)[:, 1:], axis=0)))
        if 4 <= high - low + 1 <= (end - start) / 1.8:
            yield start, end, low, high


def interior_passages(network, candidates):
    """Keep a single ruled threshold only if it divides an already enclosed interior."""
    free = np.pad((network == 0).astype(np.uint8), 1, constant_values=1)
    _, original = cv2.connectedComponents(free)
    outside = original[0, 0]
    passages = []
    for vertical, (start, end, low, high), rail in candidates:
        middle, center = (start + end) // 2, (low + high) // 2
        offset = high - low + 3
        sides = [(middle + 1, side + 1) if vertical else (side + 1, middle + 1)
                 for side in (center - offset, center + offset)]
        if any(not (0 <= y < free.shape[0] and 0 <= x < free.shape[1]) for y, x in sides):
            continue
        left, right = sides
        if original[left] in (0, outside) or original[left] != original[right]:
            continue
        bay = rectangle(start, end, low, high, vertical, source_class="measured_interior_passage")
        trial = free.copy()
        cv2.fillPoly(trial, [np.int32(bay["outer"]) + 1], 0)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(trial)
        a, b = labels[left], labels[right]
        if a and b and a != b and min(stats[a, 4], stats[b, 4]) >= max(100, network.size * .005):
            bay["interior_frame"] = {"rail_position_px": rail,
                                     "enclosed_areas_px": [int(stats[a, 4]), int(stats[b, 4])]}
            passages.append(bay)
            free, original, outside = trial, labels, labels[0, 0]
    return passages


def separates_room_faces(network, bays, predicted):
    free = np.pad((network == 0).astype(np.uint8), 1, constant_values=1)
    _, labels = cv2.connectedComponents(free)
    for bay in bays:
        (x, y), (xx, yy) = bay["outer"][::2]
        mx, my = (x + xx) // 2, (y + yy) // 2
        sides = [(y - 1, mx + 1), (yy + 3, mx + 1)] if xx - x >= yy - y else [
            (my + 1, x - 1), (my + 1, xx + 3)]
        if any(not (0 <= row < labels.shape[0] and 0 <= col < labels.shape[1]) for row, col in sides):
            return False
        a, b = (labels[side] for side in sides)
        if not a or not b or a == b:
            return False
    return preserves_enclosed_rooms(labels, predicted)


def preserves_enclosed_rooms(labels, predicted):
    """Keep rooms in a second wing even when its walls use another fill."""
    _, old, stats, _ = cv2.connectedComponentsWithStats(
        np.pad((predicted == 0).astype(np.uint8), 1, constant_values=1))
    outside_counts = np.bincount(old[labels == labels[0, 0]], minlength=len(stats))
    for i, (x, y, _, _, area) in enumerate(stats[1:], 1):
        if x and y and area >= max(100, predicted.size * .005) and outside_counts[i] > area * .1:
            return False
    return True


def filled_wall_layout(rgb, predicted):
    gray = rgb.min(axis=2)
    if not predicted.any() or np.mean(np.ptp(rgb, axis=2) > 12) > .02:
        return None
    histogram = np.bincount(gray[predicted != 0], minlength=256)
    level = 50 + int(histogram[50:180].argmax())
    if histogram[level-8:level+9].sum() < max(gray.size * .012, histogram.sum() * .22):
        return None
    mask = dark_wall_bands(gray, predicted, [], level + 24)
    bands = [(vertical, bounds) for vertical in (False, True)
             for bounds in jamb_bands(mask.T if vertical else mask)]
    if not 2 <= len(bands) <= 80:
        return None
    bays, thresholds = [], []
    for vertical, (start, end, low, high) in bands:
        raster = gray.T if vertical else gray
        rails = glazing_rail_positions(raster[:, start+3:end-2], low, high)
        if (len(rails) in (3, 4) and min(np.diff(rails)) >= 2
                and abs(rails[0] - low) <= 2 and abs(rails[-1] - high) <= 2):
            bays.append(rectangle(start, end, low, high, vertical,
                                  source_class="measured_glazing", glazing_rail=True))
            continue
        center = (low + high) / 2
        a, b = ((center, start), (center, end)) if vertical else ((start, center), (end, center))
        swing = perpendicular_leaf_and_arc(gray, a, b, high - low)
        if swing is None and end - start >= 40:
            mid = (np.asarray(a) + b) / 2
            first = perpendicular_leaf_and_arc(gray, a, mid, high - low)
            if first and first["jamb_index"] == 0:
                second = perpendicular_leaf_and_arc(gray, mid, b, high - low)
                if second and second["jamb_index"] == 1:
                    normal_axis = int(not vertical)
                    if ((first["tip"][normal_axis] - center) * (second["tip"][normal_axis] - center) > 0):
                        swing = {**first, "second_leaf": second}
        if swing:
            bays.append(rectangle(start, end, low, high, vertical,
                                  source_class="measured_swing", raster_swing=swing))
        elif len(rails) == 1 and end - start >= 3 * (high - low):
            # The line must reach both ends of a continuing wall band. This
            # excludes dimension lines crossing a room between parallel walls.
            field = mask.T if vertical else mask
            stubs = (field[low:high+1, max(0, start-5):start],
                     field[low:high+1, end+1:end+6])
            if all(stub.shape[1] == 5 and stub.mean() >= .85 for stub in stubs):
                thresholds.append((vertical, (start, end, low, high), rails[0]))
    if len({bay["source_class"] for bay in bays}) < 2:
        return None
    joined = mask.copy()
    for bay in bays:
        cv2.fillPoly(joined, [np.int32(bay["outer"])], 1)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    main = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    network = labels == main
    if np.count_nonzero(mask[network]) < .90 * np.count_nonzero(mask):
        return None
    # Never discard a measured door or window on a detached wing.
    if any(not network[bay["outer"][0][1], bay["outer"][0][0]] for bay in bays):
        return None
    closed = network.astype(np.uint8)
    passages = interior_passages(network, thresholds)
    bays.extend(passages)
    for passage in passages:
        cv2.fillPoly(closed, [np.int32(passage["outer"])], 1)
    if not separates_room_faces(closed, bays, predicted):
        return None
    return mask * network, bays, level
