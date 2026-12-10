"""Check exported room cycles against reviewed axes, measured jambs and source pixels."""

import math

import numpy as np
from window_frame_evidence import narrow_frame_rails


def reviewed_axis(line, runs):
    a, b = line.coords
    along = 0 if a[1] == b[1] else 1
    normal = a[1-along]
    lo, hi = sorted((a[along], b[along]))
    if normal == b[1-along] and any(abs(normal-n) < 1e-6 and start <= lo and hi <= end
                                    for n, start, end in runs[along]):
        return along
    return None


def audit_room_boundaries(rgb, review, lines, segments, areas, report):
    ink = rgb.max(axis=2)
    runs = [list(review["horizontal"]), list(review["vertical"])]
    for joint in review.get("offset_junctions", []):
        a, b = joint["ends"]
        along = 0 if a[1] == b[1] else 1
        middle = joint["junction"][along]
        for normal, interval in zip(joint["normals"], [(a[along], middle), (middle, b[along])]):
            runs[along].append((normal, *interval))

    holes = {}
    for bindings in report["bindings"].values():
        for binding in bindings:
            holes.setdefault(binding["wall_uuid"], []).append(binding["source"])
    # From each shared endpoint record how far the reviewed wall continues before a cut.
    continuations = {}
    scale = report["pixel_to_world"]["scale"]
    for segment, line in zip(segments, lines):
        along = reviewed_axis(line, runs)
        if along is None:
            continue
        cuts = [sorted(p[along] for p in hole.get("clear_span", hole["span"]))
                for hole in holes.get(segment["uuid"], [])]
        low, high = sorted(line.coords, key=lambda p: p[along])
        width = segment["thickness"] / scale
        continuations[low, along, width, 1] = min((a for a, _ in cuts), default=high[along])
        continuations[high, along, width, -1] = max((b for _, b in cuts), default=low[along])
    evidence = {}
    panel_checks = {}
    by_cycle_edge = {}
    for segment, line in zip(segments, lines):
        uid = segment["uuid"]
        by_cycle_edge[frozenset((segment["start"], segment["end"]))] = uid
        evidence[uid] = check_wall(line, segment["thickness"] / scale, ink, runs, holes.get(uid, []),
                                   continuations)
        panels = reviewed_partition_panels(ink, line, segment["thickness"] / scale,
                                          holes.get(uid, []), evidence[uid], review.get("image_sha256"))
        if panels:
            panel_checks[uid] = panels
            evidence[uid] = []

    report["wall_boundary_checks"] = evidence
    if panel_checks:
        report["verified_partition_panels"] = panel_checks
    for room, area in zip(report["rooms"], areas):
        cycle = area["connectors"]
        edges = [by_cycle_edge[frozenset((a, b))] for a, b in zip(cycle, cycle[1:] + cycle[:1])]
        gaps = [gap for uid in edges for gap in evidence[uid]]
        room["boundary_check"] = {"wall_uuids": edges, "unsupported_spans": gaps}
        room["uncertain"] = bool(gaps)


def reviewed_partition_panels(ink, line, thickness, holes, gaps, image_sha256):
    """Recheck the two drawn panels of an explicitly reviewed wall at its bound door."""
    if (len(holes) != 1 or len(gaps) != 2 or not image_sha256
            or any(gap["reason"] != "wall_band_unverified" for gap in gaps)):
        return None
    door = holes[0]
    decision = door.get("review") or {}
    fingerprint = decision.get("partition_fingerprint")
    if (door.get("source") != "reviewed_solid_partition" or door.get("kind") != "doors"
            or not door.get("measured_jambs") or decision.get("wall_choice") != "solid"
            or not decision.get("user_statement") or decision.get("image_sha256") != image_sha256
            or not fingerprint or door.get("opening_id") != f"reviewed-partition-door-{fingerprint}"):
        return None
    a, b = line.coords
    along = 0 if a[1] == b[1] else 1
    normal = a[1-along]
    carrier = sorted(p[along] for p in door["span"])
    jambs = sorted(p[along] for p in door["clear_span"])
    raster = ink.T if along else ink
    panels = []
    for gap, (low, high) in zip(gaps, ((carrier[0], jambs[0]), (jambs[1], carrier[1]))):
        first, last = (int(p[along]) for p in gap["span"])
        if not low < first < last < high:
            return None
        rails = narrow_frame_rails(raster, (first, normal), (last, normal), thickness)
        if not rails:
            return None
        # The detector samples inside the span. Require the two outer strokes to
        # continue to the solid wall at both ends, including the unsampled tips.
        offsets = rails["rail_offsets_px"]
        rows = [round(normal + offset) for offset in (offsets[0], offsets[-1])]
        if (first < 1 or last+1 >= raster.shape[1]
                or np.any(raster[rows, first-1:last+2] >= 140)):
            return None
        panels.append(dict(span=gap["span"], rail_offsets_px=offsets))
    return dict(image_sha256=image_sha256, partition_fingerprint=fingerprint,
                clear_span=door["clear_span"], panels=panels)


def visible_jambs(profile, first, last):
    return (profile[first-1] < 150 and profile[last+1] < 150
            and profile[first:first+2].mean() - profile[first-1] > 30
            and profile[last-1:last+1].mean() - profile[last+1] > 30
            and np.mean(profile[first:last+1] > 145) >= .7)


def door_with_crossing_stroke(raster, normal, thickness, first, last):
    """A single ink row crosses the cut. Verify both jambs on both sides of it."""
    for row in {math.floor(normal), math.ceil(normal)}:
        if (row < 1 or row+1 >= raster.shape[0]
                or abs(row-normal) + 1 > thickness/2):
            continue
        inside = slice(first, last+1)
        above, stroke, below = raster[row-1:row+2]
        flank = np.minimum(above[inside], below[inside]).astype(float)
        if (np.mean((stroke[inside] < 145) & (flank - stroke[inside] > 60)) >= .85
                and all(visible_jambs(profile, first, last)
                        and int(profile[first]) - int(profile[first-1]) > 30
                        and int(profile[last]) - int(profile[last+1]) > 30 for profile in (above, below))):
            return True
    return False


def solid_corner_jamb(raster, end, along, thickness, jamb_station, continuations):
    """Trace the solid jamb into a reviewed perpendicular wall past the corner."""
    center, normal = end[along], end[1-along]
    radius = thickness / 4
    left = min(math.ceil(center-radius), jamb_station)
    right = max(math.floor(center+radius), jamb_station)
    if not 0 < left < right < raster.shape[1]-1:
        return False
    reach = math.ceil(thickness)
    for step in (-1, 1):
        limit = continuations.get((end, 1-along, thickness, step))
        if limit is None:
            continue
        # Inspect a section beyond the host wall's face, still within the solid
        # part of the perpendicular segment and before its nearest opening.
        witness = math.floor(normal-thickness/2)-1 if step < 0 else math.ceil(normal+thickness/2)+1
        if step*(limit-witness) <= 0 or not 0 <= witness < raster.shape[0]:
            continue
        first = min(witness, math.floor(normal))
        last = max(witness, math.ceil(normal))
        if raster[first:last+1, left:right+1].max() >= 160:
            continue
        profile = raster[witness]
        flank = min(profile[max(0,left-reach):left].max(), profile[right+1:right+1+reach].max())
        if flank > float(profile[left:right+1].max()) + 35:
            return True
    return False


def continuous_wall_fill(raster, top, bottom, start, stop, thickness):
    """Verify a short lighter stripe between two already supported solid sections.

    Columns start and stop are the solid anchors; both are included in every check.
    """
    band = raster[top:bottom+1, start:stop+1].astype(float)
    fill = np.median(band, axis=0)
    expected = np.linspace(band[:, 0], band[:, -1], band.shape[1]).T
    if np.any(fill >= 160) or np.any(np.abs(band - expected) >= 35):
        return False
    # Each dark rim must run continuously at the same offset, with lighter
    # background beyond it. Two parallel lines around an empty bay are insufficient.
    depth = math.ceil(thickness / 2)
    above = raster[max(0, top-2*depth):top, start:stop+1][::-1]
    below = raster[bottom+1:bottom+1+2*depth, start:stop+1]
    for side in (above, below):
        if (len(side) <= depth or not np.any(np.all(side[:depth] < fill-35, axis=1))
                or np.any(side[depth:].max(axis=0) < fill+35)):
            return False
    return True


def check_wall(line, thickness, ink, runs, holes, continuations=None):
    a, b = line.coords
    along = reviewed_axis(line, runs)
    if along is None:
        return [{"span": [a, b], "reason": "unreviewed_axis"}]
    normal = a[1-along]
    low, high = sorted((a, b), key=lambda p: p[along])
    lo, hi = low[along], high[along]
    raster = ink.T if along else ink
    first_station, last_station = math.ceil(lo), math.floor(hi)
    radius = max(.5, thickness / 4)
    top, bottom = math.ceil(normal-radius), math.floor(normal+radius)
    if (not 0 <= first_station <= last_station < raster.shape[1]
            or not 0 <= top < bottom < raster.shape[0]):
        return [{"span": [a, b], "reason": "insufficient_raster"}]
    stations = np.arange(first_station, last_station+1)
    # A thin annotation or parallel outlines around a white void cannot attest to a solid wall.
    core = raster[top:bottom+1, stations].max(axis=0)
    reach = math.ceil(thickness * 1.5)
    upper = raster[max(0, top-reach):top]
    lower = raster[bottom+1:bottom+1+reach]
    if not len(upper) or not len(lower):
        return [{"span": [a, b], "reason": "insufficient_raster"}]
    visible = np.minimum(upper[:, stations].max(axis=0), lower[:, stations].max(axis=0)) > core.astype(float) + 35
    # Look for both lighter faces in the same local neighbourhood at a junction.
    # The dark core itself must still be continuous at every solid station.
    visible = np.lib.stride_tricks.sliding_window_view(
        np.pad(visible, reach), 2*reach+1).any(axis=1)
    supported = (core < 160) & visible
    solid = core < 160
    axis = raster[math.floor(normal):math.ceil(normal)+1].mean(axis=0)
    gaps = []
    corner_jambs = []
    for opening in holes:
        clear = opening.get("clear_span", opening["span"])
        left, right = sorted(p[along] for p in clear)
        first, last = math.ceil(left), math.floor(right)
        # Compare the first two interior pixels with the immediate solid jamb on each side.
        verified = (opening.get("measured_jambs") and 0 < first < last < len(axis)-1
                    and (visible_jambs(axis, first, last)
                         or (opening.get("kind") in ("doors", "recovered_door")
                             and door_with_crossing_stroke(raster, normal, thickness, first, last))))
        if not verified:
            gaps.append({"span": clear, "reason": "unverified_opening"})
        elif continuations:
            if 0 < left-lo <= thickness:
                corner_jambs.append((low, first-1, stations < first))
            if 0 < hi-right <= thickness:
                corner_jambs.append((high, last+1, stations > last))
        # A hole has its own check above. Only the remaining stations represent solid wall.
        inside = (stations >= first) & (stations <= last)
        supported[inside] = True
        solid[inside] = False
    for end, jamb, side in corner_jambs:
        if (not supported[side].all() and solid[side].all()
                and solid_corner_jamb(raster, end, along, thickness, jamb, continuations)):
            supported[side] = True
    # At a graph junction a jamb may hide one face until just beyond the segment.
    # Follow the same solid core in both directions. Never cross a cut or a light pixel.
    for end, step in ((low, -1), (high, 1)):
        limit = (continuations or {}).get((end, along, thickness, step))
        if limit is None:
            continue
        indices = np.arange(min(reach, len(stations)))
        if step > 0:
            indices = len(stations) - 1 - indices
        start = stations[indices[0]]
        for distance in range(1, reach+1):
            t = start + step*distance
            if not 0 <= t < raster.shape[1] or step*(limit-t) <= 0:
                break
            center = raster[top:bottom+1, t].max()
            if center >= 160:
                break
            if min(upper[:, t].max(), lower[:, t].max()) > float(center) + 35:
                nearby = indices[:reach-distance+1]
                supported[nearby] |= np.logical_and.accumulate(solid[nearby])
                break
    missing = np.flatnonzero(~supported)
    if len(missing):
        for group in np.split(missing, np.flatnonzero(np.diff(missing) > 1)+1):
            first, last = group[0], group[-1]
            if (len(group) <= thickness and first > 0 and last+1 < len(stations)
                    and np.all(core[group] >= 160) and solid[first-1] and solid[last+1]
                    and continuous_wall_fill(raster, top, bottom, stations[first-1], stations[last+1], thickness)):
                continue
            ends = [[int(t), normal] if along == 0 else [normal, int(t)] for t in stations[[first, last]]]
            gaps.append({"span": ends, "reason": "wall_band_unverified"})
    return gaps
