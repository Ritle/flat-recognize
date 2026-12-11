import argparse
import copy
import json
import math
import uuid
from pathlib import Path


def get_polygon(obj):
    for key in ("polygon", "outer", "points", "contour"):
        pts = obj.get(key)
        if pts and len(pts) >= 2:
            return pts
    return []


def get_center(obj):
    center = obj.get("center")

    if center and len(center) >= 2:
        return float(center[0]), float(center[1])

    pts = get_polygon(obj)

    if pts:
        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]

        return sum(xs) / len(xs), sum(ys) / len(ys)

    bbox = obj.get("bbox")

    if bbox and len(bbox) == 4:
        x1, y1, x2, y2 = map(float, bbox)
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    raise ValueError("Opening has no center/polygon/bbox")


def get_bbox(obj):
    bbox = obj.get("bbox")

    if bbox and len(bbox) == 4:
        return tuple(map(float, bbox))

    pts = get_polygon(obj)

    if not pts:
        return None

    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]

    return min(xs), min(ys), max(xs), max(ys)


def get_opening_length_px(obj):
    if obj.get("length") is not None:
        return float(obj["length"])

    bbox = get_bbox(obj)

    if not bbox:
        return 80.0

    x1, y1, x2, y2 = bbox

    return max(
        abs(x2 - x1),
        abs(y2 - y1)
    )


def opening_orientation(obj):
    orientation = obj.get("orientation")

    if orientation in ("horizontal", "vertical"):
        return orientation

    bbox = get_bbox(obj)

    if not bbox:
        return None

    x1, y1, x2, y2 = bbox

    if abs(x2 - x1) >= abs(y2 - y1):
        return "horizontal"

    return "vertical"


def opening_export_geometry(opening, door=False):
    """Use a verified raster bay instead of a recovered window's thick mask."""
    fallback = {"center": get_center(opening),
                "orientation": opening_orientation(opening),
                "length_px": get_opening_length_px(opening),
                "source": "segmentation"}
    if opening.get("measured_clear_span_px"):
        lo, hi = opening["measured_clear_span_px"]
        center = list(fallback["center"])
        center[int(fallback["orientation"] == "vertical")] = (lo + hi) / 2
        return dict(fallback, center=center, length_px=hi-lo, source="measured_jambs")
    if door:
        if opening.get("source_class") == "measured_swing":
            return dict(fallback, source="measured_jambs")
        if opening.get("source_class") == "surveyed_door" and "clear_span" in opening:
            lo, hi = opening["clear_span"]
            center = list(fallback["center"])
            center[int(fallback["orientation"] == "vertical")] = (lo + hi) / 2
            return dict(fallback, center=center, length_px=hi-lo, source="reviewed_clear_span")
        return fallback
    if opening.get("source_class") == "measured_glazing":
        return dict(fallback, source="measured_glazing")
    recovery = opening.get("recovery") or {}
    if (not isinstance(recovery, dict)
            or recovery.get("method") != "topology_recovered_thick_window"):
        return fallback
    evidence = recovery.get("raster_axis_evidence") or {}
    if not isinstance(evidence, dict) or evidence.get("extent_basis") != "raster_clear_bay":
        return fallback
    try:
        bay = evidence["bay_evidence"]
        jambs = [float(v) for v in bay["jamb_support"]]
        support = float(evidence["minimum_support"])
        if (len(jambs) != 2 or not all(math.isfinite(v) for v in (support, *jambs))
                or min(support, *jambs) < .8):
            return fallback
        (x0, y0), (x1, y1) = evidence["span"]
        x0, y0, x1, y1 = (float(v) for v in (x0, y0, x1, y1))
        bounds = get_bbox(opening)
        if bounds is None or not all(math.isfinite(v) for v in (x0, y0, x1, y1, *bounds)):
            return fallback
        dx, dy = abs(x1 - x0), abs(y1 - y0)
        orientation = "horizontal" if dx >= dy else "vertical"
        if (min(dx, dy) > max(dx, dy) * .1
                or orientation != fallback["orientation"]):
            return fallback
        lo, hi = ((min(x0, x1), max(x0, x1)) if orientation == "horizontal" else
                  (min(y0, y1), max(y0, y1)))
        bay_start, bay_end = float(bay["start"]), float(bay["end"])
        if (not all(math.isfinite(v) for v in (bay_start, bay_end))
                or abs(lo - bay_start) > 2 or abs(hi - bay_end) > 2):
            return fallback
        bbox_lo, bbox_hi = ((bounds[0], bounds[2]) if orientation == "horizontal" else
                            (bounds[1], bounds[3]))
        overlap = max(0, min(hi, bbox_hi) - max(lo, bbox_lo))
        if (hi - lo < max(20, (bbox_hi - bbox_lo) * .4)
                or overlap < .7 * (hi - lo)
                or hi - lo > bbox_hi - bbox_lo + 20):
            return fallback
    except (KeyError, TypeError, ValueError, OverflowError, AttributeError):
        return fallback
    return {"center": ((x0 + x1) / 2, (y0 + y1) / 2),
            "orientation": orientation, "length_px": hi - lo,
            "source": "raster_clear_bay"}


def point_to_segment(px, py, ax, ay, bx, by):
    dx = bx - ax
    dy = by - ay

    length2 = dx * dx + dy * dy

    if length2 <= 1e-9:
        return math.hypot(px - ax, py - ay), 0.0, ax, ay

    t = (
        (px - ax) * dx +
        (py - ay) * dy
    ) / length2

    t_clamped = max(0.0, min(1.0, t))

    qx = ax + t_clamped * dx
    qy = ay + t_clamped * dy

    distance = math.hypot(
        px - qx,
        py - qy
    )

    return distance, t_clamped, qx, qy


def choose_segment_binding(segments, wx, wy, required_width, orientation):
    """Rebind only when one nearby aligned segment can contain the opening."""
    candidates = []
    for item in segments:
        dx, dy = item["bx"] - item["ax"], item["by"] - item["ay"]
        length = math.hypot(dx, dy)
        distance, t, qx, qy = point_to_segment(
            wx, wy, item["ax"], item["ay"], item["bx"], item["by"])
        center = t * length
        overhang = max(0.0, required_width / 2 - center,
                       center + required_width / 2 - length)
        aligned = (orientation == "horizontal" and abs(dy) <= abs(dx) * .27
                   or orientation == "vertical" and abs(dx) <= abs(dy) * .27)
        perpendicular = (orientation == "horizontal" and abs(dy) > abs(dx) * 3.7
                         or orientation == "vertical" and abs(dx) > abs(dy) * 3.7)
        candidates.append({"segment": item["segment"], "distance": distance, "t": t,
                           "qx": qx, "qy": qy, "world_x": wx, "world_y": wy,
                           "overhang": overhang, "aligned": aligned, "length_cm": length,
                           "perpendicular": perpendicular})
    if not candidates:
        return None
    nearest = min(candidates, key=lambda candidate: candidate["distance"])
    if nearest["aligned"] and nearest["overhang"] <= 5:
        nearest["selection"] = "nearest"
        return nearest
    feasible = [candidate for candidate in candidates
                if (candidate["aligned"] and candidate["overhang"] <= 1
                    and candidate["distance"] <= nearest["distance"] + max(3, required_width * .05)
                    and candidate["distance"] <= max(20, candidate["segment"].get("thickness", 20) * 1.5))]
    if len(feasible) == 1:
        chosen = feasible[0]
        chosen["selection"] = "span_aware"
        chosen["nearest_distance"] = nearest["distance"]
        return chosen
    nearest["selection"] = "ambiguous" if feasible else "nearest"
    if feasible:
        nearest["alternative_wall_uuids"] = sorted(
            candidate["segment"]["uuid"] for candidate in feasible)
    return nearest


def binding_rejection_reasons(binding, required_width):
    """Reject placements already considered severe by the final quality gate."""
    if binding is None:
        return ["no_wall_segments"]
    thickness = float(binding["segment"].get("thickness", 20))
    threshold = max(20, thickness * 1.5)
    reasons = []
    if binding.get("perpendicular"):
        reasons.append("perpendicular_wall")
    if binding["distance"] > threshold * 2:
        reasons.append("far_from_wall")
    if binding["overhang"] > max(20, required_width * .25):
        reasons.append("exceeds_segment")
    return reasons


def door_width_cm(recognized_width, opening=None):
    # These detectors measure the span between jambs. The swing confirms
    # the door type, but the shorter moving leaf does not size its wall cut.
    if opening and (opening.get("source_class") in ("measured_swing", "outlined_wall_frame", "surveyed_door")
                    or opening.get("measured_clear_span_px")):
        return float(recognized_width)
    if opening and opening.get("source_class") == "unmarked_interior_gap" and opening.get("classification", {}).get("user_confirmed"):
        # The two measured jambs already define the clear span.
        return float(recognized_width)
    return max(40.0, float(recognized_width) * 1.12)


def fit_opening_to_wall(width, position, length, thickness, minimum, left=-.5, right=.5):
    """Fit a small endpoint overrun. left/right are hole limits per cm of model width."""
    if not left < 0 < right or length <= 0:
        return None
    center = length * position / 100
    if center + left * width >= 0 and center + right * width <= length:
        return None
    fitted = min(width, length / (right - left))
    shift_to = min(max(center, -left * fitted), length - right * fitted)
    if fitted < max(minimum, .75 * width) or abs(shift_to - center) > thickness / 2:
        return None
    return fitted, 100 * shift_to / length


def find_door_template(template):
    for level in template.get("levels", []):
        for element in level.get("elements", []):
            if element.get("type") == "doorItem":
                return copy.deepcopy(element)

    return None


def build_hole_shape(width_cm, height_cm):
    half_width_m = width_cm / 200.0
    height_m = height_cm / 100.0

    return [
        {
            "x": round(half_width_m, 5),
            "y": round(height_m, 5)
        },
        {
            "x": round(-half_width_m, 5),
            "y": round(height_m, 5)
        },
        {
            "x": round(-half_width_m, 5),
            "y": 0
        },
        {
            "x": round(half_width_m, 5),
            "y": 0
        },
        {
            "x": round(half_width_m, 5),
            "y": round(height_m, 5)
        }
    ]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "project_json",
        help="JSON generated by build_project_json.py"
    )

    parser.add_argument(
        "classified_json",
        help="JSON containing classified doors/windows"
    )

    parser.add_argument(
        "rooms_json",
        help="rooms JSON used for project generation"
    )

    parser.add_argument(
        "template_json",
        help="original application JSON containing a doorItem"
    )

    parser.add_argument(
        "--output",
        default="output/project_with_doors.json"
    )

    parser.add_argument(
        "--windows-output",
        default="output/window_bindings.json"
    )

    parser.add_argument(
        "--door-height",
        type=float,
        default=202.5
    )

    parser.add_argument(
        "--max-wall-distance",
        type=float,
        default=50.0,
        help="Maximum distance from opening center to segment, cm"
    )

    parser.add_argument("--bindings-output", help="Optional door/window binding diagnostics JSON")
    parser.add_argument("--geometry-report", help="Exact transform from polygon geometry export")

    args = parser.parse_args()

    with open(args.project_json, "r", encoding="utf-8") as f:
        project = json.load(f)

    with open(args.classified_json, "r", encoding="utf-8") as f:
        classified = json.load(f)

    with open(args.rooms_json, "r", encoding="utf-8") as f:
        room_data = json.load(f)

    with open(args.template_json, "r", encoding="utf-8") as f:
        template = json.load(f)

    level = project["levels"][0]

    connectors = {
        c["uuid"]: c
        for c in level["connectors"]
    }

    segments = level["segments"]

    # -------------------------------------------------------
    # Находим границы исходной геометрии в пикселях.
    #
    # build_project_json расширял bbox помещения на половину
    # толщины стены. Повторяем ту же идею.
    # -------------------------------------------------------

    rooms = room_data.get("rooms", [])

    if not rooms:
        raise RuntimeError("No rooms found")

    wall_thickness_cm = float(
        segments[0].get("thickness", 20)
    )

    project_x = [
        float(c["x"])
        for c in connectors.values()
    ]

    project_y = [
        float(c["y"])
        for c in connectors.values()
    ]

    project_min_x = min(project_x)
    project_max_x = max(project_x)

    project_min_y = min(project_y)
    project_max_y = max(project_y)

    # Для текущего проекта исходный scale был приблизительно 1.
    # Получаем реальный масштаб обратно через размеры проекта.
    raw_min_x = float("inf")
    raw_max_x = float("-inf")
    raw_min_y = float("inf")
    raw_max_y = float("-inf")

    room_boxes = []

    for room in rooms:
        bbox = room.get("bbox")

        if bbox and len(bbox) == 4:
            x1, y1, x2, y2 = map(float, bbox)
        else:
            pts = get_polygon(room)

            if not pts:
                continue

            xs = [float(p[0]) for p in pts]
            ys = [float(p[1]) for p in pts]

            x1 = min(xs)
            x2 = max(xs)
            y1 = min(ys)
            y2 = max(ys)

        room_boxes.append(
            (x1, y1, x2, y2)
        )

    if not room_boxes:
        raise RuntimeError("No usable room bounding boxes")

    # Предварительная оценка масштаба.
    room_min_x = min(b[0] for b in room_boxes)
    room_max_x = max(b[2] for b in room_boxes)

    room_min_y = min(b[1] for b in room_boxes)
    room_max_y = max(b[3] for b in room_boxes)

    preliminary_scale_x = (
        (project_max_x - project_min_x) /
        max(room_max_x - room_min_x, 1.0)
    )

    preliminary_scale_y = (
        (project_max_y - project_min_y) /
        max(room_max_y - room_min_y, 1.0)
    )

    preliminary_scale = (
        preliminary_scale_x +
        preliminary_scale_y
    ) / 2.0

    half_wall_px = (
        wall_thickness_cm /
        max(preliminary_scale, 0.0001) /
        2.0
    )

    for x1, y1, x2, y2 in room_boxes:
        raw_min_x = min(
            raw_min_x,
            x1 - half_wall_px
        )

        raw_max_x = max(
            raw_max_x,
            x2 + half_wall_px
        )

        raw_min_y = min(
            raw_min_y,
            y1 - half_wall_px
        )

        raw_max_y = max(
            raw_max_y,
            y2 + half_wall_px
        )

    source_width = raw_max_x - raw_min_x
    source_height = raw_max_y - raw_min_y

    scale_x = (
        (project_max_x - project_min_x) /
        max(source_width, 1.0)
    )

    scale_y = (
        (project_max_y - project_min_y) /
        max(source_height, 1.0)
    )
    geometry_transform = None
    if args.geometry_report:
        geometry_report = json.loads(Path(args.geometry_report).read_text(encoding="utf-8"))
        if geometry_report.get("adapter") == "polygon":
            geometry_transform = geometry_report["pixel_to_world"]
            scale_x = float(geometry_transform["scale_x"])
            scale_y = float(geometry_transform["scale_y"])
            if not all(math.isfinite(float(v)) for v in geometry_transform.values()) or min(scale_x, scale_y) <= 0:
                raise ValueError("Invalid polygon geometry coordinate transform")

    print()
    print("Coordinate transform")
    print(
        f"scale_x = {scale_x:.4f} cm/px"
    )
    print(
        f"scale_y = {scale_y:.4f} cm/px"
    )

    def pixel_to_world(px, py):
        if geometry_transform is not None:
            return (float(geometry_transform["origin_x"]) + px * scale_x,
                    float(geometry_transform["origin_y"]) + py * scale_y)
        wx = (
            project_min_x +
            (px - raw_min_x) * scale_x
        )

        wy = (
            project_min_y +
            (py - raw_min_y) * scale_y
        )

        return wx, wy

    # -------------------------------------------------------
    # Готовим геометрию segments.
    # -------------------------------------------------------

    segment_geometry = []

    for segment in segments:
        a = connectors[
            segment["start"]
        ]

        b = connectors[
            segment["end"]
        ]

        segment_geometry.append({
            "segment": segment,
            "ax": float(a["x"]),
            "ay": float(a["y"]),
            "bx": float(b["x"]),
            "by": float(b["y"]),
        })

    unplaced = []

    def bind_opening(opening, door=False, kind="windows"):
        export_geometry = opening_export_geometry(opening, door=door)
        px, py = export_geometry["center"]

        wx, wy = pixel_to_world(
            px,
            py
        )

        orientation = export_geometry["orientation"]
        length_px = export_geometry["length_px"]

        if orientation == "horizontal":
            width_cm = (
                length_px * scale_x
            )
        elif orientation == "vertical":
            width_cm = (
                length_px * scale_y
            )
        else:
            width_cm = (
                length_px *
                ((scale_x + scale_y) / 2.0)
            )

        required_width = door_width_cm(width_cm, opening) if door else width_cm
        best = choose_segment_binding(segment_geometry, wx, wy,
                                      required_width, orientation)
        if geometry_transform is not None:
            reasons = binding_rejection_reasons(best, required_width)
            if reasons:
                unplaced.append({"opening_id": opening.get("id"),
                    "opening_kind": "doors" if door else kind,
                    "pixel_center": [px, py], "bbox": opening.get("bbox"),
                    "reasons": reasons,
                    "wall_uuid": best["segment"]["uuid"] if best else None,
                    "distance_to_wall_cm": round(best["distance"], 2) if best else None,
                    "overhang_cm": round(best["overhang"], 2) if best else None})
                return None
        if best is None:
            return None

        best["position"] = best["t"] * 100.0

        best["width_cm"] = width_cm
        best["fit_to_wall"] = (geometry_transform is not None and best["aligned"]
                               and best["selection"] != "ambiguous"
                               and best["distance"] <= best["segment"]["thickness"] / 2)
        best["orientation"] = orientation
        best["pixel_center"] = [px, py]
        best["geometry_source"] = export_geometry["source"]

        return best

    # -------------------------------------------------------
    # DOORS
    # -------------------------------------------------------

    door_template = find_door_template(
        template
    )

    if door_template is None:
        raise RuntimeError(
            "Template JSON contains no doorItem"
        )

    output_elements = []

    door_bindings = []

    doors = classified.get(
        "doors",
        []
    )

    for index, opening in enumerate(doors):
        binding = bind_opening(opening, door=True)

        if binding is None:
            continue

        if (
            binding["distance"] >
            args.max_wall_distance
        ):
            print(
                f"WARNING: door {index + 1} "
                f"is {binding['distance']:.1f} cm "
                f"from nearest segment"
            )

        segment = binding["segment"]

        thickness = float(
            segment.get(
                "thickness",
                wall_thickness_cm
            )
        )

        width_cm = door_width_cm(binding["width_cm"], opening)
        adjustment = {}
        if binding["fit_to_wall"]:
            fitted = fit_opening_to_wall(width_cm, binding["position"], binding["length_cm"],
                                         segment["thickness"], 40)
            if fitted:
                adjustment = {"initial_width_cm": width_cm, "initial_position_percent": binding["position"]}
                width_cm, binding["position"] = fitted

        door = copy.deepcopy(
            door_template
        )

        door_uuid = str(
            uuid.uuid4()
        )

        door["uuid"] = door_uuid

        door["type"] = "doorItem"

        door["name"] = (
            f"wall_item_door_{index + 1}"
        )

        # Materials in the template reference the original door UUID.
        # Each generated door must point its materials to its own UUID.
        for material in door.get("materials", []):
            material["itemUuid"] = door_uuid

        door["size"] = {
            "x": round(width_cm, 3),
            "y": round(
                args.door_height,
                3
            ),
            "z": round(
                thickness,
                3
            )
        }

        wall = door.setdefault(
            "wall",
            {}
        )

        wall["uuid"] = (
            segment["uuid"]
        )

        wall["position"] = round(
            binding["position"],
            6
        )

        wall["alignment"] = 0.5
        wall["offset"] = 0
        wall["side"] = "left"

        wall["holeShape"] = (
            build_hole_shape(
                width_cm,
                args.door_height
            )
        )

        door["position"] = {
            "z": 0
        }

        door["recess"] = 0
        door["doorOpensOutwards"] = False

        # Сохраняем тип/модель двери из template,
        # но корректируем scale под распознанный размер.
        model = door.get("model")

        if model:
            model_size = model.get(
                "size",
                {}
            )

            mx = float(
                model_size.get("x", width_cm)
                or width_cm
            )

            my = float(
                model_size.get(
                    "y",
                    args.door_height
                )
                or args.door_height
            )

            mz = float(
                model_size.get("z", thickness)
                or thickness
            )

            door["scale"] = {
                "x": width_cm / mx,
                "y": args.door_height / my,
                "z": thickness / mz
            }

        output_elements.append(
            door
        )

        door_bindings.append({
            **adjustment,
            "door": index + 1,
            "opening_id": opening.get("id"),
            "element_uuid": door_uuid,
            "pixel_center": binding["pixel_center"],
            "wall_uuid": segment["uuid"],
            "position_percent": round(
                binding["position"],
                3
            ),
            "width_cm": round(
                width_cm,
                2
            ),
            "distance_to_wall_cm": round(
                binding["distance"],
                2
            ),
            "selection": binding["selection"],
            "alternative_wall_uuids": binding.get("alternative_wall_uuids", []),
            "orientation": binding["orientation"],
        })

    # -------------------------------------------------------
    # WINDOWS
    #
    # Пока только точная геометрическая привязка.
    # Структуру windowItem не выдумываем без реального
    # windowItem из вашего приложения.
    # -------------------------------------------------------

    window_bindings = []

    passage_bindings = []
    if classified.get("passages"):
        from build_graph_project import opening_element
        template_path = Path(__file__).resolve().parents[1] / "test/template_passage.json"
        passage_project = json.loads(template_path.read_text(encoding="utf-8"))
        passage_template = next(e for level in passage_project["levels"] for e in level["elements"]
                                if e["type"] == "wallOpening")
        for index, opening in enumerate(classified["passages"], 1):
            binding = bind_opening(opening, kind="passages")
            if binding is None:
                continue
            segment = binding["segment"]
            width, position = binding["width_cm"], binding["position"]
            if binding["fit_to_wall"]:
                fitted = fit_opening_to_wall(width, position, binding["length_cm"], segment["thickness"], 0)
                if fitted:
                    width, position = fitted
            item = opening_element(passage_template, "wallOpening", segment, position, width)
            output_elements.append(item)
            passage_bindings.append(dict(passage=index, opening_id=opening["id"], element_uuid=item["uuid"],
                                         wall_uuid=segment["uuid"], width_cm=width, position_percent=position,
                                         distance_to_wall_cm=binding["distance"], orientation=binding["orientation"],
                                         pixel_center=binding["pixel_center"]))

    windows = classified.get(
        "windows",
        []
    )

    for index, opening in enumerate(windows):
        binding = bind_opening(
            opening
        )

        if binding is None:
            continue

        segment = binding["segment"]

        # Keep subpixel precision at a jamb shared with an adjoining door.
        measured_glazing = binding["geometry_source"] == "measured_glazing"
        window_bindings.append({
            **({"fit_wall_length_cm": binding["length_cm"], "fit_wall_thickness_cm": segment["thickness"]}
               if binding["fit_to_wall"] else {}),
            "window": index + 1,
            "opening_id": opening.get("id"),

            "pixel_center":
                binding["pixel_center"],

            "world_center": [
                round(
                    binding["world_x"],
                    3
                ),
                round(
                    binding["world_y"],
                    3
                )
            ],

            "wall_uuid":
                segment["uuid"],

            "position_percent":
                round(
                    binding["position"],
                    6 if measured_glazing else 3
                ),

            "width_cm":
                round(
                    binding["width_cm"],
                    4 if measured_glazing else 2
                ),

            "distance_to_wall_cm":
                round(
                    binding["distance"],
                    2
                ),

            "selection": binding["selection"],
            "alternative_wall_uuids": binding.get("alternative_wall_uuids", []),

            "orientation":
                binding["orientation"],
            "geometry_source": binding["geometry_source"],
        })

    # -------------------------------------------------------
    # В project пока добавляем двери.
    # -------------------------------------------------------

    level["elements"] = (
        output_elements
    )

    output_path = Path(
        args.output
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            project,
            f,
            indent=2,
            ensure_ascii=False
        )

    windows_path = Path(
        args.windows_output
    )

    windows_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with windows_path.open(
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            {
                "windows": window_bindings
            },
            f,
            indent=2,
            ensure_ascii=False
        )

    if args.bindings_output:
        bindings_path = Path(args.bindings_output)
        bindings_path.parent.mkdir(parents=True, exist_ok=True)
        bindings_path.write_text(json.dumps({"doors": door_bindings, "windows": window_bindings, "passages": passage_bindings,
                                            "unplaced": unplaced},
                                            indent=2, ensure_ascii=False), encoding="utf-8")

    print()
    print("DONE")
    print()
    print(
        f"Doors detected:      {len(doors)}"
    )
    print(
        f"Doors added:         {len(output_elements)}"
    )
    print(
        f"Windows detected:    {len(windows)}"
    )
    print(
        f"Windows bound:       {len(window_bindings)}"
    )
    print()
    print(
        f"Project:  {output_path}"
    )
    print(
        f"Windows:  {windows_path}"
    )

    print()
    print("Door bindings:")

    for item in door_bindings:
        print(
            f"  Door {item['door']}: "
            f"wall={item['wall_uuid']} "
            f"position={item['position_percent']}% "
            f"width={item['width_cm']}cm "
            f"distance={item['distance_to_wall_cm']}cm"
        )

    print()
    print("Window bindings:")

    for item in window_bindings:
        print(
            f"  Window {item['window']}: "
            f"wall={item['wall_uuid']} "
            f"position={item['position_percent']}% "
            f"width={item['width_cm']}cm "
            f"distance={item['distance_to_wall_cm']}cm"
        )


if __name__ == "__main__":
    main()
