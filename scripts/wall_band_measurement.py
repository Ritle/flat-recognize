"""Measure structural wall bands beside openings and straight wall axes."""

import math
import statistics
from collections import defaultdict

import numpy as np
from shapely.geometry import LineString, Point


def sample_straight_wall_band(walls, line, nominal_width, *, centered=False):
    """Find one stable source-wall strip across five cuts of a straight axis."""
    if walls.is_empty or line.length < 30 or nominal_width <= 0:
        return None
    (ax, ay), (bx, by) = line.coords
    dx, dy = bx - ax, by - ay
    length = math.hypot(dx, dy)
    nx, ny = -dy / length, dx / length
    reach = max(100, nominal_width * 5)
    samples = []
    # For an established centreline, measure its body clear of the end junctions.
    stations = (.25, .375, .5, .625, .75) if centered else (.15, .3, .5, .7, .85)
    for fraction in stations:
        x, y = ax + dx * fraction, ay + dy * fraction
        center = Point(x, y)
        cut = walls.intersection(LineString([
            (x - nx * reach, y - ny * reach),
            (x + nx * reach, y + ny * reach)]))
        pieces = ([cut] if cut.geom_type == "LineString" else
                  list(getattr(cut, "geoms", [])))
        nearby = [piece for piece in pieces
                  if piece.geom_type == "LineString" and 8 <= piece.length <= reach
                  and piece.distance(center) <= max(12, nominal_width * .75)]
        if centered:
            nearby = [piece for piece in nearby if piece.distance(center) <= 1e-4]
            if len(nearby) != 1:
                return None
        if not nearby:
            return None
        band = max(nearby, key=lambda piece: piece.length)
        middle = band.interpolate(.5, normalized=True)
        samples.append({"width": band.length,
                        "offset": (middle.x - x) * nx + (middle.y - y) * ny})
    widths = [sample["width"] for sample in samples]
    offsets = [sample["offset"] for sample in samples]
    if (max(widths) > min(widths) * 1.4
            or max(offsets) - min(offsets) > max(4, min(widths) * .2)):
        return None
    offset = statistics.median(offsets)
    if centered:
        if max(map(abs, offsets)) > 1.5 or max(widths) - min(widths) > 2:
            return None
    elif any(value * offset <= 0 for value in offsets):
        return None
    return {"median_width_px": statistics.median(widths),
            "median_offset_px": offset, "normal": (nx, ny)}


def exposed_fill_width(gray, fill_level, axis, center, start, end):
    """Measure opposing faces between two corner footprints in a filled CAD wall."""
    if gray is None or fill_level is None or end - start < 10:
        return None
    field = gray.T if axis == 0 else gray
    cross = round(center)
    if start < 0 or end >= len(field) or not 1 <= cross < field.shape[1] - 1:
        return None
    widths = []
    # Sample the middle of each bin so a corner outline cannot become a face.
    stations = start + (np.arange(7) + .5) * (end - start) / 7
    for along in stations.round().astype(int):
        scan = field[along]
        # A dimension mark can darken the fill. Require the actual wall colour
        # across most of each section and visible background on both sides.
        background = scan > fill_level + 8
        left = np.flatnonzero(background[:cross])
        right = np.flatnonzero(background[cross:])
        if not len(left) or not len(right):
            return None
        lo, hi = left[-1] + 1, cross + right[0] - 1
        if (hi - lo < 8 or abs((lo + hi) / 2 - center) > 1.5
                or np.mean(np.abs(scan[lo:hi+1].astype(float) - fill_level) <= 2) < .6):
            return None
        widths.append(int(hi - lo))
    return statistics.median(widths) if max(widths) - min(widths) <= 2 else None


def color_wall_widths(edges, support, walls, gray, fill_level, nominal_width):
    """Measure walls first, then resolve joins using only directly measured neighbours."""
    widths = {}
    incident = defaultdict(list)
    for a, b, line in edges:
        p, q = line.coords
        incident[a].append((b, p, q))
        incident[b].append((a, q, p))
        band = sample_straight_wall_band(support, line, nominal_width, centered=True)
        if band:
            widths[frozenset((a, b))] = (band["median_width_px"], "centered_cuts")
    direct = widths.copy()
    for a, b, line in edges:
        key = frozenset((a, b))
        p, q = line.coords
        axis = 0 if p[1] == q[1] else 1
        normal = 1 - axis
        if key in direct or p[normal] != q[normal]:
            continue
        straight = []
        transverse = []
        for node in (a, b):
            side = []
            for other, here, there in incident[node]:
                band = direct.get(frozenset((node, other)))
                if band is None:
                    continue
                if here[normal] == there[normal]:
                    straight.append(band[0])
                elif here[axis] == there[axis]:
                    side.append((band[0], there[normal] - here[normal]))
            transverse.append(side)

        width = None
        if (straight and max(straight) - min(straight) <= 1
                and line.length <= min(straight) / 2 and max(len(incident[a]), len(incident[b])) >= 3):
            width, method = statistics.median(straight), "collinear_junction"
        elif all(transverse):
            start_side, end_side = transverse if p[axis] < q[axis] else reversed(transverse)
            start_width, start_dir = max(start_side)
            end_width, end_dir = max(end_side)
            lo, hi = sorted((p[axis], q[axis]))
            # At a change in wall thickness on a common outer face the short
            # connector represents the join to the narrower wall.
            if (len(incident[a]) == len(incident[b]) == 2 and start_dir * end_dir < 0
                    and abs(line.length - abs(start_width - end_width) / 2) <= 1
                    and line.length <= min(start_width, end_width)):
                width, method = min(start_width, end_width), "wall_thickness_transition"
            else:
                width = exposed_fill_width(gray, fill_level, axis, p[normal],
                                           lo + start_width / 2, hi - end_width / 2)
                method = "exposed_fill_faces"
        if width is None:
            continue
        footprint = line.buffer(width / 2, cap_style=2)
        if method == "exposed_fill_faces":
            # Engraved dimensions can interrupt the segmentation inside the band.
            supported = walls.intersection(footprint).area >= .95 * footprint.area
        else:
            supported = walls.covers(footprint) or walls.buffer(1).covers(footprint)
        if supported:
            widths[key] = (width, method)
    return widths


def flanking_wall_band(walls, span):
    """Measure wall-mask thickness and axis just beyond both ends of a bay."""
    if walls.is_empty:
        return None
    (x0, y0), (x1, y1) = span
    horizontal = abs(x1 - x0) >= abs(y1 - y0)
    lo, hi = sorted((x0, x1) if horizontal else (y0, y1))
    center = (y0 + y1) / 2 if horizontal else (x0 + x1) / 2
    length = hi - lo
    reach = max(100, length * .6)
    offsets = (5, 10, 20)
    sides, axes = {}, {}
    for name, sign, endpoint in (("before", -1, lo), ("after", 1, hi)):
        widths, centers = [], []
        for offset in offsets:
            position = endpoint + sign * offset
            line = (LineString([(position, center - reach),
                                (position, center + reach)]) if horizontal else
                    LineString([(center - reach, position),
                                (center + reach, position)]))
            sample = walls.intersection(line)
            pieces = ([sample] if sample.geom_type == "LineString" else
                      list(getattr(sample, "geoms", [])))
            nearby = [piece for piece in pieces
                      if piece.geom_type == "LineString" and piece.length >= 5
                      and piece.distance(Point(position, center) if horizontal else
                                         Point(center, position)) <= 15]
            if nearby:
                best = max(nearby, key=lambda piece: piece.length)
                widths.append(best.length)
                centers.append(best.centroid.y if horizontal else best.centroid.x)
        if widths:
            sides[name] = round(statistics.median(widths), 2)
            axes[name] = round(statistics.median(centers), 2)
    if not sides:
        return None
    consistent = (len(sides) == 2 and
                  max(sides.values()) <= min(sides.values()) * 1.5)
    return {"sampled_sides_px": sides,
            "sampled_axes_px": axes,
            "median_thickness_px": round(statistics.median(sides.values()), 2),
            "consistent_flanks": consistent}
