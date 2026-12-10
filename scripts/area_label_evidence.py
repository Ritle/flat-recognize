"""Verify a repeated raised unit symbol using labels inside other room contours."""

import cv2
import numpy as np


def raised_unit_patch(gray, window):
    x0, y0, x1, y1 = np.rint(window["bbox"]).astype(int)
    if not (6 <= y1-y0 <= 48 and 1 <= (x1-x0)/(y1-y0) <= 2.5):
        return None
    left, top = max(0, x0-3), max(0, y0-3)
    ink = (gray[top:y1+4, left:x1+4] < 160).astype(np.uint8)
    if not ink.size:
        return None
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    footprint = np.zeros_like(ink)
    points = np.rint(window["outer"]).astype(np.int32) - [left, top]
    cv2.fillPoly(footprint, [points.astype(np.int32)], 1)
    counts = np.bincount(labels[(footprint & ink) != 0], minlength=len(stats))
    glyphs = [i for i in range(1, len(stats)) if counts[i] >= 4]
    for base in glyphs:
        x, y, w, h, _ = stats[base]
        if not (4 <= h and .5*h <= w <= 1.5*h and x > 0 and y+h < ink.shape[0]):
            continue
        for exponent in glyphs:
            sx, sy, sw, sh, _ = stats[exponent]
            if not (0 <= sx-x-w <= .5*h and 0 < sy < y and .25*h <= sh <= h
                    and sw < w and sy+sh <= y+.65*h and sx+sw < ink.shape[1]):
                continue
            if counts[base] + counts[exponent] >= .85 * counts.sum():
                return [int(left+x-1), int(top+sy-1), int(left+sx+sw+1), int(top+y+h+1)]
    return None


def repeated_in_room_interiors(gray, patch, rooms):
    x0, y0, x1, y1 = patch
    sample = gray[y0:y1, x0:x1]
    scores = cv2.matchTemplate(gray, sample, cv2.TM_CCOEFF_NORMED)
    height, width = sample.shape
    radius = np.hypot(width, height) / 2 + 2
    ys, xs = np.where(scores >= .9)
    examples = []
    for room in rooms:
        contour = np.asarray(room["polygon"], np.float32)
        if cv2.pointPolygonTest(contour, ((x0+x1)/2, (y0+y1)/2), True) >= -radius:
            return []  # The candidate itself must be clear of every known room and its facade.
        for y, x in zip(ys, xs):
            point = (float(x+width/2), float(y+height/2))
            if cv2.pointPolygonTest(contour, point, True) > radius:
                examples.append({"room_id": room["id"], "center": list(point),
                                 "correlation": round(float(scores[y, x]), 3)})
                break
    return examples
