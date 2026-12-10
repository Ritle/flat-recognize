"""Check exported room cycles against reviewed axes, measured jambs and source pixels."""

import math

import numpy as np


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
    evidence = {}
    by_cycle_edge = {}
    for segment, line in zip(segments, lines):
        uid = segment["uuid"]
        by_cycle_edge[frozenset((segment["start"], segment["end"]))] = uid
        evidence[uid] = check_wall(line, segment["thickness"] / report["pixel_to_world"]["scale"],
                                   ink, runs, holes.get(uid, []))

    report["wall_boundary_checks"] = evidence
    for room, area in zip(report["rooms"], areas):
        cycle = area["connectors"]
        edges = [by_cycle_edge[frozenset((a, b))] for a, b in zip(cycle, cycle[1:] + cycle[:1])]
        gaps = [gap for uid in edges for gap in evidence[uid]]
        room["boundary_check"] = {"wall_uuids": edges, "unsupported_spans": gaps}
        room["uncertain"] = bool(gaps)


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


def check_wall(line, thickness, ink, runs, holes):
    a, b = line.coords
    along = 0 if a[1] == b[1] else 1
    normal = a[1-along]
    lo, hi = sorted((a[along], b[along]))
    if (normal != b[1-along] or not any(abs(normal-n) < 1e-6 and start <= lo and hi <= end
                                         for n, start, end in runs[along])):
        return [{"span": [a, b], "reason": "unreviewed_axis"}]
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
    flanks = (raster[max(0, top-reach):top, stations], raster[bottom+1:bottom+1+reach, stations])
    if any(not len(flank) for flank in flanks):
        return [{"span": [a, b], "reason": "insufficient_raster"}]
    visible = np.minimum(flanks[0].max(axis=0), flanks[1].max(axis=0)) > core.astype(float) + 35
    # Look for both lighter faces in the same local neighbourhood at a junction.
    # The dark core itself must still be continuous at every solid station.
    visible = np.lib.stride_tricks.sliding_window_view(
        np.pad(visible, reach), 2*reach+1).any(axis=1)
    supported = (core < 160) & visible
    axis = raster[math.floor(normal):math.ceil(normal)+1].mean(axis=0)
    gaps = []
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
        # A hole has its own check above. Only the remaining stations represent solid wall.
        supported[(stations >= first) & (stations <= last)] = True
    missing = stations[~supported]
    if len(missing):
        for group in np.split(missing, np.flatnonzero(np.diff(missing) > 1)+1):
            ends = [[int(t), normal] if along == 0 else [normal, int(t)] for t in (group[0], group[-1])]
            gaps.append({"span": ends, "reason": "wall_band_unverified"})
    return gaps
