"""Deterministic export checks. The quality grade is not model confidence/accuracy."""

import argparse
import json
import math
from pathlib import Path

from shapely.geometry import Polygon

from add_openings import opening_export_geometry
from audit_opening_bindings import calibrated_wall_trace
from audit_project_opening_holes import audit_project_opening_holes


def finite(value):
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def original_classification_method(opening):
    """A type choice does not repair the geometry of a recovered opening."""
    classification = opening.get("classification")
    while isinstance(classification, dict):
        method = classification.get("method")
        if method != "user_selected":
            return method
        classification = classification.get("previous")
    return None


def dimension_line_errors(lines, scale):
    """Compare the exported scale with the distances between reviewed dimension marks."""
    errors = []
    for line in lines:
        span = line.get("span") if isinstance(line, dict) else None
        if not (isinstance(span, list) and len(span) == 2
                and all(isinstance(p, (list, tuple)) and len(p) == 2 and all(map(finite, p)) for p in span)
                and finite(line.get("length_cm")) and line["length_cm"] > 0):
            return None
        distance = math.dist(*span)
        if not distance:
            return None
        errors.append(abs(distance - line["length_cm"] / scale))
    return errors


def collinear_wall_span(segments, coords, wall_id, position, width):
    """Measure an opening against degree-two collinear continuations, without changing geometry."""
    segment = segments[wall_id]
    start, end = segment["start"], segment["end"]
    length = math.dist(coords[start], coords[end])
    incident = {uid: [] for uid in coords}
    for candidate in segments.values():
        a, b = candidate.get("start"), candidate.get("end")
        if a in incident and b in incident and a != b:
            incident[a].append((b, candidate["uuid"]))
            incident[b].append((a, candidate["uuid"]))

    def extension(previous, current):
        added = 0.0
        chain = []
        seen = {wall_id}
        base = (coords[current][0] - coords[previous][0],
                coords[current][1] - coords[previous][1])
        base_length = math.hypot(*base)
        cosine = math.cos(math.radians(5))
        while len(incident[current]) == 2:
            other = next(((point, uid) for point, uid in incident[current]
                          if point != previous), None)
            if other is None or other[1] in seen:
                break
            point, uid = other
            incoming = (coords[current][0] - coords[previous][0],
                        coords[current][1] - coords[previous][1])
            outgoing = (coords[point][0] - coords[current][0],
                        coords[point][1] - coords[current][1])
            a, b = math.hypot(*incoming), math.hypot(*outgoing)
            if (a <= 1e-6 or b <= 1e-6 or base_length <= 1e-6
                    or sum(x * y for x, y in zip(incoming, outgoing)) < a * b * cosine
                    or sum(x * y for x, y in zip(base, outgoing)) < base_length * b * cosine):
                break
            added += b
            chain.append(uid)
            seen.add(uid)
            previous, current = current, point
        return added, chain

    before, before_ids = extension(end, start)
    after, after_ids = extension(start, end)
    center = length * position / 100
    overhang = max(0, width / 2 - (before + center),
                   width / 2 - (after + length - center))
    return {"wall_chain_length_cm": round(before + length + after, 2),
            "wall_chain_overhang_cm": round(overhang, 2),
            "wall_chain_segments": before_ids[::-1] + [wall_id] + after_ids}


def verified_window_cuts(windows, project, bindings, geometry, segments, coords):
    """Match the serialized hole ends to the two raster jambs on the measured facade."""
    verified = set()
    if not (project and bindings and geometry and geometry.get("adapter") == "polygon"
            and len(project["levels"]) == 1):
        return verified
    transform = geometry.get("pixel_to_world")
    if not isinstance(transform, dict):
        return verified
    sx, sy, ox, oy = (transform.get(key) for key in ("scale_x", "scale_y", "origin_x", "origin_y"))
    if not all(map(finite, (sx, sy, ox, oy))) or min(sx, sy) <= 0:
        return verified
    try:
        audit = audit_project_opening_holes(project)
    except (AttributeError, KeyError, TypeError, ValueError):
        # Older or incomplete elements cannot attest to the final serialized cuts.
        return verified
    if audit["status"] != "pass":
        return verified
    cuts = {cut["element_uuid"]: cut for cut in audit["openings"] if cut["type"] == "windowItem"}
    rows = bindings["windows"]
    for window in windows:
        uid = window.get("id")
        matches = [row for row in rows if row.get("opening_id") == uid]
        if not isinstance(uid, int) or len(matches) != 1:
            continue
        row = matches[0]
        element_id = row.get("element_uuid")
        if not isinstance(element_id, str) or sum(r.get("element_uuid") == element_id for r in rows) != 1:
            continue
        cut = cuts.get(element_id)
        if not cut or row.get("geometry_source") != "raster_clear_bay" or cut["wall_uuid"] != row.get("wall_uuid"):
            continue
        wall_id = cut["wall_uuid"]
        trace = calibrated_wall_trace(window, segments[wall_id], geometry, segments)
        if not trace or trace["status"] != "matched":
            continue
        try:
            measured = opening_export_geometry(window)
            evidence = window["recovery"]["raster_axis_evidence"]
            rails = evidence["rails_px"]
            if (measured["source"] != "raster_clear_bay" or evidence.get("method") != "paired_raster_rails"
                    or len(rails) != 2 or not all(map(finite, rails)) or not 0 < rails[1] - rails[0] <= 18):
                continue
            along = 0 if measured["orientation"] == "horizontal" else 1
            jambs = sorted(float(point[along]) for point in evidence["span"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        a, b = coords[wall_id]
        endpoints = []
        for offset in (cut["hole_start_cm"], cut["hole_end_cm"]):
            t = offset / cut["wall_length_cm"]
            x = (a[0] + t * (b[0] - a[0]) - ox) / sx
            y = (a[1] + t * (b[1] - a[1]) - oy) / sy
            endpoints.append((x, y) if along == 0 else (y, x))
        # Allow two source pixels for rasterization and the template's rounded hole edges.
        if all(abs(long - jamb) <= 2 and rails[0] - 2 <= normal <= rails[1] + 2
               for (long, normal), jamb in zip(sorted(endpoints), jambs)):
            verified.add(uid)
    return verified


def validate_recognition(rooms, project=None, bindings=None, scale=1.0, geometry=None,
                         *, allow_empty_rooms=False):
    issues = []
    metrics = {}

    def issue(code, severity, message, **context):
        issues.append(dict(code=code, severity=severity, message=message, **context))

    if geometry is not None:
        if not isinstance(geometry, dict):
            issue("invalid_geometry_report", "error", "Некорректный отчёт геометрии экспорта.")
            geometry = {}
        metrics["geometry_adapter"] = geometry.get("adapter")
        for message in geometry.get("errors", []):
            issue("unsupported_geometry", "error", message)
        for message in geometry.get("warnings", []):
            issue("geometry_warning", "warning", message)
        graph_gaps = geometry.get('topology_gaps_omitted', [])
        if isinstance(graph_gaps, list):
            for gap in graph_gaps:
                if isinstance(gap, dict) and gap.get('reason') == 'interior_raster_line_without_confirmed_type':
                    issue('graph_unresolved_internal_gap', 'warning',
                          'Тип проёма на внутренней границе не определён; требуется проверка.',
                          span=gap.get('span'), opening_type='unresolved')
        geometry_bindings = geometry.get('bindings', {})
        window_bindings = geometry_bindings.get('windows', []) if isinstance(geometry_bindings, dict) else []
        for binding in window_bindings if isinstance(window_bindings, list) else []:
            context = binding.get('exterior_context', {}) if isinstance(binding, dict) else {}
            if not isinstance(context, dict):
                continue
            status = context.get('status')
            if status in ('interior', 'unknown'):
                issue('interior_window_candidate' if status == 'interior' else 'window_exterior_unverified',
                      'warning',
                      'Кандидат окна расположен внутри здания; тип проёма требует проверки.' if status == 'interior'
                      else 'Не подтверждён выход окна наружу: внешний контур неполон или неоднозначен.',
                      element_uuid=binding.get('element_uuid'), bridge_index=binding.get('bridge_index'),
                      exterior_context=context)
        for change in geometry.get("extended_window_endcaps", []):
            issue("window_endcap_corner_adjusted", "warning",
                  "Граница комнаты у окна продлена по линиям исходного изображения; "
                  "проверьте форму комнаты и положение окна.",
                  opening_id=change.get("window_id"), room_id=change.get("room_id"),
                  corner_shift_px=change.get("corner_shift_px"),
                  added_room_area_px2=change.get("added_room_area_px2"))
        for change in geometry.get("realigned_exterior_wall_axes", []):
            issue("exterior_wall_axis_realigned", "warning",
                  "Ось наружной стены сдвинута по подтверждённой растровой полосе; "
                  "проверьте форму комнаты и соединения стен.",
                  wall_uuid=change.get("wall_uuid"),
                  room_index=change.get("room_index"),
                  axis_shift_px=change.get("axis_shift_px"),
                  source_support=change.get("source_support"))
        for change in geometry.get("calibrated_wall_thickness", []):
            issue("facade_wall_thickness_calibrated", "warning",
                  "Толщина наружной стены измерена рядом с восстановленным окном; "
                  "проверьте фасад и его соединения.",
                  wall_uuid=change.get("wall_uuid"),
                  opening_ids=change.get("opening_ids"),
                  measured_thickness_cm=change.get("measured_thickness_cm"))

    def objects(data, key, location):
        value = data.get(key)
        if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
            issue("invalid_array", "error", f"Некорректный список {location}.{key}.")
            return []
        return value

    def polygon(points, location):
        if (not isinstance(points, list) or len(points) < 3
                or any(not isinstance(p, (list, tuple)) or len(p) != 2
                       or not all(finite(v) for v in p) for p in points)):
            issue("invalid_polygon", "error", f"Некорректные координаты: {location}.")
            return None
        result = Polygon(points)
        if not result.is_valid or result.area <= 1e-6:
            issue("invalid_polygon", "error", f"Контур вырожден или пересекает себя: {location}.")
            return None
        return result

    def overlaps(polygons, location):
        maximum = 0.0
        for i, (name, a) in enumerate(polygons):
            for other, b in polygons[i + 1:]:
                ratio = a.intersection(b).area / min(a.area, b.area)
                maximum = max(maximum, ratio)
                if ratio >= 0.2:
                    issue("massive_overlap", "error", f"Значительное наложение помещений: {name}, {other}.",
                          overlap_ratio=round(ratio, 4))
                elif ratio >= 0.05:
                    issue("room_overlap", "warning", f"Проверьте наложение помещений: {name}, {other}.",
                          overlap_ratio=round(ratio, 4))
        metrics[location + "_max_overlap_ratio"] = round(maximum, 4)

    if not isinstance(rooms, dict):
        issue("invalid_rooms", "error", "Результат выделения комнат должен быть JSON-объектом.")
        rooms = {}
    source_rooms = objects(rooms, "rooms", "recognition")
    if not source_rooms:
        # Only the explicit graph adapter may export walls without room cycles.
        # All project/reference/size checks below still apply to this graph.
        levels = project.get("levels") if isinstance(project, dict) else None
        has_walls = (isinstance(levels, list)
                     and any(isinstance(level, dict) and level.get("segments")
                             for level in levels))
        if allow_empty_rooms and has_walls:
            issue("no_rooms", "warning", "Замкнутые помещения не найдены; проверьте граф стен.")
        else:
            issue("no_rooms", "error", "Замкнутые помещения не найдены; экспорт заблокирован.")
    source_polygons = []
    for index, room in enumerate(source_rooms):
        name = f"исходная комната {index + 1}"
        shape = polygon(room.get("polygon"), name)
        if shape is not None:
            source_polygons.append((name, shape))
        if room.get("uncertain"):
            check = room.get("boundary_check")
            candidates = check.get("unsupported_spans", []) if isinstance(check, dict) else []
            spans = []
            for candidate in candidates if isinstance(candidates, list) else []:
                segment = candidate.get("span") if isinstance(candidate, dict) else None
                if (isinstance(segment, (list, tuple)) and len(segment) == 2
                        and all(isinstance(p, (list, tuple)) and len(p) == 2 and all(map(finite, p))
                                for p in segment)):
                    spans.append(candidate)
            if spans:
                location = spans[0]["span"][0]
                issue("uncertain_room", "warning",
                      f"{name}: проверьте границу на исходном плане около ({location[0]:g}, {location[1]:g}) px. "
                      f"Участков для проверки — {len(spans)}.", room_index=index + 1, unsupported_spans=spans)
            else:
                issue("uncertain_room", "warning", f"{name}: граница восстановлена предположительно.")
    overlaps(source_polygons, "source")
    diagnostics = rooms.get("diagnostics", {})
    if not isinstance(diagnostics, dict):
        diagnostics = {}
    reconciliation = diagnostics.get("topology_window_reconciliation", {})
    if diagnostics.get("unconfirmed_exterior_gap"):
        issue("unconfirmed_exterior_gap", "error",
              "В наружной стене есть разрыв без обозначения. Уточните, дверь это или открытый проём.")
    pruned = (reconciliation.get("removed_from_room_mask", [])
              if isinstance(reconciliation, dict) else [])
    if pruned:
        inactive = {item.get("id"): item.get("classification", {}) for item in rooms.get("topology_only_openings", [])
                    if item.get("topology_mask_use") is False}
        verified = set()
        for change in reconciliation.get("candidates", []):
            if change.get("status") != "accepted":
                continue
            ids, wall = change.get("opening_ids", []), change.get("raster_wall", {})
            if not (change.get("unsupported_after") == 0 and change.get("unsupported_before", 0) > 0
                    and wall.get("min_wall_radius_px", 0) >= 2 and wall.get("max_removed_ink_radius_px", 2) <= 1.4):
                continue
            if (change.get("reason") == "duplicate_layers_at_verified_wall"
                    and len(ids) == 2 and all(uid in inactive for uid in ids)
                    and inactive[ids[0]].get("method") == "duplicate_parallel_window_layer"
                    and inactive[ids[0]].get("paired_with") == ids[1]
                    and inactive[ids[1]].get("method") in ("one_sided_unconfirmed_window", "no_jamb_unconfirmed_window")):
                verified.update(ids)
            uid = change.get("opening_id")
            if (change.get("reason") == "one_sided_strip_at_verified_wall"
                    and inactive.get(uid, {}).get("method") == "one_sided_unconfirmed_window"
                    and change.get("mask_pixels_removed", 0) > 0
                    and isinstance(change.get("room_id"), int)
                    and any(room.get("id") == change["room_id"] for room in source_rooms)):
                verified.add(uid)
        if verified:
            issue("room_boundary_verified_on_raster", "warning",
                  "Граница помещения уточнена по непрерывной полосе стены на исходном изображении.",
                  opening_ids=sorted(verified))
        pending = [uid for uid in pruned if uid not in verified]
        if pending:
            issue("topology_mask_change_unconfirmed", "error",
                  "Контур сомнительного окна автоматически исключён из маски помещений; "
                  "форма комнат улучшилась, но требует подтверждения до экспорта.",
                  opening_ids=pending)
    reviewed_partitions = diagnostics.get("reviewed_partition_closures", [])
    if reviewed_partitions:
        issue("reviewed_partition_geometry_unconfirmed", "error",
              "Пользователь разделил помещения, но в выбранном разрыве не подтверждена "
              "стена или дверь с полотном; экспорт заблокирован.",
              partition_ids=[item.get("partition_id") for item in reviewed_partitions])
    reviewed_doors = diagnostics.get("reviewed_door_closures", [])
    if reviewed_doors:
        issue("reviewed_door_binding_pending", "warning",
              "Пользователь подтвердил дверь по полотну; проверьте её положение и привязку к стене.",
              opening_ids=[item.get("opening_id") for item in reviewed_doors])
    interior_filter = diagnostics.get("interior_window_filter", {})
    if isinstance(interior_filter, dict) and interior_filter.get("topology_stable") is False:
        issue("unstable_room_topology", "error",
              "После удаления ложных окон контуры комнат изменились; экспорт заблокирован.")
    if isinstance(interior_filter, dict):
        for change in interior_filter.get("endcap_room_geometry_changes", []):
            if not isinstance(change, dict) or not change.get("material"):
                continue
            issue("endcap_room_geometry_change", "warning",
                  "После удаления ложного края окна локально изменяется площадь комнаты; "
                  "проверьте контур у оконного проёма.",
                  source_opening_id=change.get("opening_id"),
                  parent_window_id=change.get("parent_window_id"),
                  added_room_area_px2=change.get("added_room_area_px2"),
                  removed_room_area_px2=change.get("removed_room_area_px2"))
    if isinstance(interior_filter, dict) and interior_filter.get("ambiguous_windows", 0):
        candidates = interior_filter.get("ambiguous_candidates", [])
        identified = [candidate for candidate in candidates
                      if isinstance(candidate, dict) and isinstance(candidate.get("id"), int)]
        if identified:
            for candidate in identified:
                issue("same_room_window_ambiguous", "warning",
                      f"Оконный проём {candidate['id']}: по обе стороны одна распознанная комната; "
                      "проверьте тип проёма и границы помещений.",
                      opening_id=candidate["id"], opening_kind="windows")
        else:
            issue("same_room_window_ambiguous", "warning",
                  "У некоторых окон по обе стороны одна распознанная комната; проверьте проёмы и границы помещений.")
    if isinstance(interior_filter, dict):
        if interior_filter.get("method") == "reviewed_window_uncertainty":
            for key, description in (("deep_interior_candidates", "находится глубоко внутри комнаты"),
                                     ("detached_interior_candidates", "опирается на изолированные контуры внутри комнаты"),
                                     ("perpendicular_endcaps", "похоже на неподтверждённый край другого окна")):
                for candidate in interior_filter.get(key, []):
                    if isinstance(candidate, dict) and isinstance(candidate.get("id"), int):
                        issue("reviewed_window_unsupported", "warning",
                              f"Оконный проём {candidate['id']} {description}; проверьте его после уточнения.",
                              opening_id=candidate["id"], opening_kind="windows",
                              reason=candidate.get("reason"))
        for candidate in interior_filter.get("parallel_window_candidates", []):
            if isinstance(candidate, dict) and isinstance(candidate.get("id"), int):
                issue("parallel_window_ambiguous", "warning",
                      f"Оконный проём {candidate['id']} пересекается с параллельным кандидатом "
                      "и не имеет двух подтверждённых косяков; проверьте оба проёма.",
                      opening_id=candidate["id"], opening_kind="windows",
                      paired_with=candidate.get("paired_with", []))
    diagnostic_warnings = diagnostics.get("warnings", [])
    for warning in diagnostic_warnings if isinstance(diagnostic_warnings, list) else []:
        if geometry and geometry.get("adapter") == "polygon" and warning == "Есть помещения сложной формы; текущий экспорт упрощает их до прямоугольников.":
            continue
        if isinstance(warning, str):
            issue("room_diagnostic", "warning", warning)
    outside = diagnostics.get("outside_fraction_in_structure")
    if finite(outside):
        metrics["outside_fraction_in_structure"] = outside
        if outside >= 0.25:
            issue("possible_leak", "warning", "Внешний фон занимает значительную часть области плана; возможна потеря комнат.")
    doors = objects(rooms, "doors", "recognition")
    windows = objects(rooms, "windows", "recognition")
    for window in windows:
        if (window.get("classification") or {}).get("method") == "interior_frame_without_glazing":
            issue("interior_frame_without_glazing", "warning",
                  "Между двумя помещениями виден проём без подтверждённого остекления. Уточните его тип.",
                  opening_id=window.get("id"), opening_kind="windows",
                  room_ids=window.get("interior_frame", {}).get("room_ids", []))
    passages = objects(rooms, "passages", "recognition") if 'passages' in rooms else []
    if any(p.get("interior_frame") or p.get("source_class") in
           ("unmarked_exterior_gap", "unmarked_interior_gap", "outlined_wall_frame") for p in passages):
        issue("passage_template_height", "warning", "Высота открытого проёма взята из шаблона (180 см).")
    if not windows:
        issue("no_windows", "warning", "Окна не распознаны; проверьте проёмы на исходном изображении.")
    if isinstance(bindings, dict):
        unplaced = bindings.get("unplaced", [])
        if not isinstance(unplaced, list) or any(not isinstance(item, dict) for item in unplaced):
            issue("invalid_binding", "error", "Некорректная диагностика неразмещённых проёмов.")
        else:
            metrics["unplaced_openings"] = len(unplaced)
            for item in unplaced:
                issue("opening_unplaced", "error",
                      f"Проём {item.get('opening_id')}: подходящая стена не найдена; "
                      "проверьте распознавание проёма и геометрию стен.",
                      opening_id=item.get("opening_id"), opening_kind=item.get("opening_kind"),
                      pixel_center=item.get("pixel_center"), reasons=item.get("reasons"),
                      attempted_wall_uuid=item.get("wall_uuid"),
                      distance_to_wall_cm=item.get("distance_to_wall_cm"))
    dimension_lines = (geometry or {}).get("dimension_lines")
    layout = rooms.get("meta", {}).get("outlined_wall_layout")
    if dimension_lines is None and isinstance(layout, dict) and layout.get("reviewed_ink"):
        dimension_lines = layout.get("dimension_lines")
    if dimension_lines is None:
        dimension_lines = rooms.get("meta", {}).get("dimension_lines")
    if not finite(scale) or scale <= 0:
        issue("invalid_scale", "error", "Масштаб должен быть положительным конечным числом.")
    elif isinstance(dimension_lines, list) and dimension_lines:
        errors_px = dimension_line_errors(dimension_lines, scale)
        if errors_px and max(errors_px) <= 1:
            issue("scale_checked_on_dimensions", "info",
                  f"Масштаб {scale:g} см/пиксель проверен по размерным линиям исходного плана.",
                  max_error_px=round(max(errors_px), 4), dimension_count=len(errors_px))
        else:
            issue("scale_reference_mismatch", "warning",
                  "Проверьте масштаб проекта и координаты размерных отметок на плане.")
    else:
        issue("approximate_scale", "info", f"Масштаб {scale:g} см/пиксель задан без проверки по известной длине; физические размеры приблизительны.")
    metrics.update(rooms=len(source_rooms), detected_doors=len(doors), detected_windows=len(windows))
    review_decisions = rooms.get("review_decisions", []) if isinstance(rooms, dict) else []
    topology_only = rooms.get("topology_only_openings", []) if isinstance(rooms, dict) else []
    if isinstance(topology_only, list) and topology_only:
        active = sum(opening.get("topology_mask_use") is not False
                     for opening in topology_only if isinstance(opening, dict))
        if active:
            issue("topology_only_openings", "warning",
                  f"Неподтверждённые оконные кандидаты использованы для построения комнат, но исключены из проекта "
                  f"({active}); проверьте проёмы и контуры.")
    if isinstance(review_decisions, list) and review_decisions:
        metrics["user_review_choices"] = len(review_decisions)
        issue("user_review_applied", "warning",
              f"Пользователь уточнил проёмы ({len(review_decisions)}); проверьте итоговую геометрию.")
    reviewed_rooms = rooms.get("reviewed_rooms", []) if isinstance(rooms, dict) else []
    if isinstance(reviewed_rooms, list) and reviewed_rooms:
        ignored_count = sum(item.get("choice") == "ignore" for item in reviewed_rooms
                            if isinstance(item, dict))
        metrics["user_room_choices"] = len(reviewed_rooms)
        issue("user_room_review_applied", "warning",
              f"Пользователь уточнил небольшие области ({len(reviewed_rooms)}), "
              f"исключено из проекта: {ignored_count}; проверьте контуры соседних помещений.")

    exported = {"doorItem": 0, "windowItem": 0, "wallOpening": 0}
    bindings_by_element = {}
    if isinstance(bindings, dict):
        for opening_kind, index_key in (("doors", "door"), ("windows", "window"), ("passages", "passage")):
            rows = bindings.get(opening_kind)
            if isinstance(rows, list):
                for row in rows:
                    if isinstance(row, dict) and isinstance(row.get("element_uuid"), str):
                        bindings_by_element[row["element_uuid"]] = {
                            "opening_kind": opening_kind,
                            "opening_index": row.get(index_key),
                            "opening_id": row.get("opening_id"),
                        }
    all_segments = {}
    all_segment_coords = {}
    if project is not None:
        if not isinstance(project, dict):
            issue("invalid_project", "error", "Проект должен быть JSON-объектом.")
            project = {}
        levels = objects(project, "levels", "project")
        if not levels:
            issue("no_levels", "error", "В проекте нет этажей.")
        area_count = 0
        segment_count = connector_count = 0
        for index, level in enumerate(levels):
            label = f"этаж {index + 1}"

            def index_objects(key):
                result = {}
                for item in objects(level, key, label):
                    uid = item.get("uuid")
                    if not isinstance(uid, str) or not uid or uid in result:
                        issue("invalid_uuid", "error", f"{label}: отсутствующий или повторный UUID в {key}.")
                    else:
                        result[uid] = item
                return result

            connectors = index_objects("connectors")
            segments = index_objects("segments")
            areas = index_objects("areas")
            elements = index_objects("elements")
            segment_count += len(segments)
            connector_count += len(connectors)
            coords = {}
            for uid, connector in connectors.items():
                x, y = connector.get("x"), connector.get("y")
                if not finite(x) or not finite(y):
                    issue("invalid_coordinate", "error", f"{label}: некорректные координаты узла {uid}.")
                else:
                    coords[uid] = (x, y)
            edges = set()
            neighbours = {uid: set() for uid in connectors}
            for uid, segment in segments.items():
                start, end = segment.get("start"), segment.get("end")
                if not isinstance(start, str) or not isinstance(end, str) or start not in coords or end not in coords:
                    issue("missing_connector", "error", f"{label}: стена {uid} ссылается на отсутствующий узел.")
                    continue
                length = math.dist(coords[start], coords[end])
                if length <= 1e-6:
                    issue("zero_segment", "error", f"{label}: стена {uid} имеет нулевую длину.")
                edges.add(frozenset((start, end)))
                neighbours[start].add(end)
                neighbours[end].add(start)
                all_segments[uid] = segment
                all_segment_coords[uid] = (coords[start], coords[end])
                thickness = segment.get("thickness")
                height = segment.get("height")
                if not finite(thickness) or thickness <= 0 or not finite(height) or height <= 0:
                    issue("invalid_wall_size", "error", f"{label}: некорректная толщина или высота стены {uid}.")
            for uid, connector in connectors.items():
                adjacency = connector.get("adjacency")
                if (not isinstance(adjacency, list) or any(not isinstance(c, str) for c in adjacency)
                        or set(adjacency) != neighbours[uid]):
                    issue("invalid_adjacency", "error", f"{label}: связи узла {uid} не соответствуют стенам.")
            shapes = []
            for uid, area in areas.items():
                cycle = area.get("connectors")
                if (not isinstance(cycle, list) or len(cycle) < 3
                        or any(not isinstance(c, str) or c not in coords for c in cycle)):
                    issue("invalid_area", "error", f"{label}: некорректный контур помещения {uid}.")
                    continue
                # Both implicit and explicit closure are accepted.
                if cycle[-1] == cycle[0]:
                    cycle = cycle[:-1]
                if len(set(cycle)) != len(cycle):
                    issue("invalid_area", "error", f"{label}: повторные узлы контура {uid}.")
                if any(frozenset((a, b)) not in edges for a, b in zip(cycle, cycle[1:] + cycle[:1])):
                    issue("unclosed_area", "error", f"{label}: граница помещения {uid} не замкнута стенами.")
                shape = polygon([coords[c] for c in cycle], f"{label}, помещение {uid}")
                if shape is not None:
                    shapes.append((uid, shape))
            overlaps(shapes, f"level_{index}")
            area_count += len(areas)
            for uid, element in elements.items():
                kind = element.get("type")
                if kind not in exported:
                    continue
                exported[kind] += 1
                wall = element.get("wall")
                if not isinstance(wall, dict):
                    wall = {}
                wall_id = wall.get("uuid")
                if not isinstance(wall_id, str) or wall_id not in segments:
                    issue("missing_wall", "error", f"Проём {uid} ссылается на отсутствующую стену.")
                position = wall.get("position")
                if not finite(position) or not 0 <= position <= 100:
                    issue("opening_position", "error", f"Положение проёма {uid} выходит за пределы стены.")
                size = element.get("size", {})
                if (not isinstance(size, dict) or any(not finite(size.get(k)) or size[k] <= 0 for k in ("x", "y"))):
                    issue("opening_size", "error", f"Некорректные размеры проёма {uid}.")
                elif isinstance(wall_id, str) and wall_id in segments and finite(position):
                    segment = segments[wall_id]
                    a, b = segment.get("start"), segment.get("end")
                    if isinstance(a, str) and isinstance(b, str) and a in coords and b in coords:
                        length = math.dist(coords[a], coords[b])
                        half = size["x"] / 2
                        center = length * position / 100
                        overhang = max(0, half - center, center + half - length)
                        if overhang > 5:
                            severe = overhang > max(20, size["x"] * .25)
                            chain = collinear_wall_span(segments, coords, wall_id,
                                                        position, size["x"])
                            issue("opening_exceeds_segment", "error" if severe else "warning",
                                  f"Проём {uid} выходит за конец стены; проверьте ширину и привязку.",
                                  overhang_cm=round(overhang, 2), severe=severe,
                                  wall_length_cm=round(length, 2),
                                  opening_width_cm=round(size["x"], 2),
                                  wall_position_percent=position, wall_uuid=wall_id,
                                  **chain,
                                  element_uuid=uid, **bindings_by_element.get(uid, {}))
                materials = element.get("materials", [])
                if not isinstance(materials, list) or any(not isinstance(m, dict) or m.get("itemUuid") != uid for m in materials):
                    issue("material_reference", "error", f"Материалы проёма {uid} ссылаются на другой объект.")
                if kind == "doorItem" and not element.get("model"):
                    issue("no_door_leaf", "error", f"У двери {uid} отсутствует модель дверного полотна.")
                if kind == 'wallOpening':
                    hole = wall.get('holeShape')
                    points = [[p.get('x'), p.get('y')] for p in hole if isinstance(p, dict)] if isinstance(hole, list) else []
                    shape = polygon(points, f'открытый проём {uid}')
                    if shape is not None and isinstance(size, dict) and all(finite(size.get(k)) for k in ('x', 'y')):
                        x0,y0,x1,y1 = shape.bounds
                        if max(abs((x1-x0)*100-size['x']), abs(y1*100-size['y']), abs(y0*100), abs((x0+x1)*100)) > .02:
                            issue('invalid_passage_hole', 'error', 'Вырез открытого проёма не соответствует его размерам.')
                    position3d = element.get('position', {})
                    if not isinstance(position3d, dict) or position3d.get('z') != 0:
                        issue('invalid_passage_floor', 'error', 'Открытый проход должен начинаться от пола.')
        if area_count != len(source_rooms):
            issue("room_count_mismatch", "error", "Число помещений в проекте отличается от результата распознавания.")
        for kind, detected in (("doorItem", doors), ("windowItem", windows), ("wallOpening", passages)):
            if exported[kind] != len(detected):
                issue("unbound_openings", "warning", f"Не все проёмы перенесены в проект ({kind}: {exported[kind]} из {len(detected)}).")
        metrics.update(exported_rooms=area_count, exported_doors=exported["doorItem"], exported_windows=exported["windowItem"],
                       exported_passages=exported['wallOpening'],
                       exported_segments=segment_count, exported_connectors=connector_count)
        if bindings is None:
            issue("missing_binding_diagnostics", "warning", "Нет диагностики расстояния проёмов до стен.")
        else:
            if not isinstance(bindings, dict):
                issue("invalid_binding", "error", "Диагностика привязок должна быть JSON-объектом.")
                bindings = {}
            for key, item_kind, index_key in (('doors','doorItem','door'), ('windows','windowItem','window'), ('passages','wallOpening','passage')):
                if key == 'passages' and key not in bindings and not exported[item_kind]:
                    continue
                rows = objects(bindings, key, "bindings")
                if len(rows) != exported[item_kind]:
                    issue("binding_count_mismatch", "error", "Число диагностических привязок отличается от числа проёмов проекта.")
                for binding in rows:
                    distance = binding.get("distance_to_wall_cm")
                    wall_id = binding.get("wall_uuid")
                    opening_index = binding.get(index_key)
                    segment = all_segments.get(wall_id) if isinstance(wall_id, str) else None
                    if segment is None or not finite(distance) or distance < 0:
                        issue("invalid_binding", "error", "Некорректная диагностическая привязка проёма.")
                        continue
                    orientation = binding.get("orientation")
                    if "initial_width_cm" in binding:
                        issue("opening_fitted_to_wall", "warning",
                              "Ширина или положение проёма уточнены по концам сегмента стены.",
                              opening_id=binding.get("opening_id"), wall_uuid=wall_id,
                              initial_width_cm=binding["initial_width_cm"], width_cm=binding.get("width_cm"),
                              initial_position_percent=binding.get("initial_position_percent"),
                              position_percent=binding.get("position_percent"))
                    endpoints = all_segment_coords.get(wall_id)
                    if orientation in ("horizontal", "vertical") and endpoints is not None:
                        (ax, ay), (bx, by) = endpoints
                        dx, dy = abs(bx - ax), abs(by - ay)
                        perpendicular = (orientation == "horizontal" and dy > dx * 3.7
                                         or orientation == "vertical" and dx > dy * 3.7)
                        if perpendicular:
                            issue("opening_perpendicular_wall", "error",
                                  f"Проём {key} {opening_index} привязан к поперечной стене; проверьте классификацию и геометрию.",
                                  opening_kind=key, opening_index=opening_index, wall_uuid=wall_id,
                                  opening_id=binding.get("opening_id"),
                                  pixel_center=binding.get("pixel_center"))
                    thickness = segment.get("thickness", 20)
                    threshold = max(20, thickness * 1.5) if finite(thickness) else 30
                    if distance > threshold:
                        severe = distance > threshold * 2
                        issue("opening_far_from_wall", "error" if severe else "warning",
                              f"Проём {key} находится далеко от стены ({distance:g} см).",
                              distance_cm=distance, threshold_cm=threshold, severe=severe,
                              opening_kind=key, opening_index=opening_index, wall_uuid=wall_id,
                              opening_id=binding.get("opening_id"),
                              pixel_center=binding.get("pixel_center"))
    recovered = [w for w in windows if original_classification_method(w) == "topology_recovered_thick_window"]
    verified = set()
    if recovered and not any(i["severity"] == "error" for i in issues):
        verified = verified_window_cuts(recovered, project, bindings, geometry, all_segments, all_segment_coords)
    for window in recovered:
        uid = window.get("id")
        if isinstance(uid, int) and uid in verified:
            issue("recovered_window_cut_verified", "warning",
                  f"Окно {uid}: вырез совпадает с рамой и обоими косяками на растре; проверьте тип окна.",
                  opening_id=uid, opening_kind="windows")
        else:
            issue("thick_window_geometry_unresolved", "error" if bindings is not None else "warning",
                  f"Окно {uid}: толстый контур восстановлен для замыкания комнаты, "
                  "но положение и форма окна для экспорта не подтверждены.",
                  opening_id=uid, opening_kind="windows",
                  thickness_px=window.get("thickness"), length_px=window.get("length"))
    errors = list(dict.fromkeys(i["message"] for i in issues if i["severity"] == "error"))
    warnings = list(dict.fromkeys(i["message"] for i in issues if i["severity"] != "error"))
    warning_codes = {i["code"] for i in issues if i["severity"] == "warning"}
    status = "invalid" if errors else "review" if warning_codes else "good"
    return dict(version=1, status=status, export_allowed=not errors,
                quality=0.0 if errors else round(max(0.1, 1 - len(warning_codes) * 0.08), 2),
                warnings=warnings, errors=errors, issues=issues, metrics=metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rooms", type=Path, required=True)
    parser.add_argument("--project", type=Path)
    parser.add_argument("--bindings", type=Path)
    parser.add_argument("--geometry", type=Path)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    def load(path):
        return json.loads(path.read_text(encoding="utf-8")) if path else None

    try:
        result = validate_recognition(load(args.rooms), load(args.project), load(args.bindings), args.scale, load(args.geometry))
    except (OSError, ValueError) as exc:
        result = dict(version=1, status="invalid", quality=0.0, export_allowed=False,
                      warnings=[], errors=[f"Не удалось прочитать диагностические JSON: {exc}"], issues=[], metrics={})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"QUALITY: {result['status']} (grade={result['quality']})")
    for message in result["warnings"] + result["errors"]:
        print(message)
    return 0 if result["export_allowed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
