"""Describe uncertain openings and apply explicit user choices before export."""

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path


CHOICES = {"door", "window", "ignore", "open_passage"}
MAX_ANSWERS = 50


def image_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def opening_fingerprint(opening):
    geometry = {"id": opening.get("id"), "outer": opening.get("outer")}
    encoded = json.dumps(geometry, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:20]


def opening_location(opening):
    points = opening.get("outer") or []
    xs = [float(point[0]) for point in points]
    ys = [float(point[1]) for point in points]
    if not xs or not ys:
        raise ValueError("Opening has no polygon")
    bbox = [round(min(xs), 2), round(min(ys), 2),
            round(max(xs), 2), round(max(ys), 2)]
    return bbox, [round((bbox[0] + bbox[2]) / 2, 2),
                  round((bbox[1] + bbox[3]) / 2, 2)]


def opening_choices(opening):
    source = opening.get("source_class")
    if source in ("unmarked_exterior_gap", "unmarked_interior_gap", "measured_gate"):
        return ["door", "open_passage", "ignore"]
    if source == "outlined_wall_frame" or opening.get("interior_frame"):
        return ["door", "window", "open_passage", "ignore"]
    return ["door", "window", "ignore"]


def make_review_questions(classified, quality, source_sha256):
    """Only create actionable questions; a question is never a quality approval."""
    reasons = {}
    severity = {}
    geometry = {}
    paired_with = {}
    doors, windows = classified.get("doors", []), classified.get("windows", [])
    topology_only = classified.get("topology_only_openings", [])
    opening_ids = {opening.get("id") for opening in doors + windows + topology_only}
    for issue in (quality or {}).get("issues", []):
        if issue.get("code") not in ("opening_perpendicular_wall", "opening_far_from_wall",
                                     "opening_exceeds_segment", "same_room_window_ambiguous",
                                     "parallel_window_ambiguous", "reviewed_window_unsupported",
                                     "thick_window_geometry_unresolved", "opening_unplaced"):
            continue
        uid = issue.get("opening_id")
        if not isinstance(uid, int):
            kind = issue.get("opening_kind")
            index = issue.get("opening_index")
            openings = doors if kind == "doors" else windows if kind == "windows" else []
            if not isinstance(index, int) or index < 1 or index > len(openings):
                continue
            uid = openings[index - 1].get("id")
        if uid not in opening_ids:
            continue
        reasons.setdefault(uid, set()).add(issue["code"])
        severity[uid] = max(severity.get(uid, 0), 2 if issue.get("severity") == "error" else 1)
        if issue["code"] == "opening_exceeds_segment":
            geometry[uid] = {key: issue.get(key) for key in
                             ("overhang_cm", "opening_width_cm", "wall_length_cm",
                              "wall_chain_length_cm", "wall_chain_overhang_cm")}
        if issue["code"] == "parallel_window_ambiguous":
            paired_with[uid] = [partner for partner in issue.get("paired_with", [])
                                if isinstance(partner, int) and partner in opening_ids]
    candidates = doors + windows + classified.get("passages", []) + classified.get("unconfirmed_openings", []) + topology_only + [opening for opening in classified.get("rejected_openings", [])
                                     if (opening.get("classification") or {}).get("method") == "user_ignored"]
    topology_ids = {opening.get("id") for opening in topology_only}
    questions = []
    seen = set()
    for opening in candidates:
        uid = opening.get("id")
        if not isinstance(uid, int) or uid in seen:
            continue
        seen.add(uid)
        classification = opening.get("classification") or {}
        if classification.get("requires_review"):
            method = classification.get("method")
            reason = (method if method in ("door_arc_missing_jamb", "unmarked_exterior_gap", "unmarked_interior_gap",
                                          "duplicate_parallel_window_layer",
                                          "one_sided_window_endcap",
                                          "one_sided_unconfirmed_window",
                                          "no_jamb_unconfirmed_window", "interior_frame_without_glazing",
                                          "detached_interior_window",
                                          "topology_recovered_thick_window")
                      else "classification_uncertain")
            reasons.setdefault(uid, set()).add(reason)
        if classification.get("method") in ("duplicate_parallel_window_layer",
                                            "one_sided_window_endcap"):
            partner = classification.get("paired_with")
            paired_with[uid] = [partner] if isinstance(partner, int) else []
        if classification.get("method") in ("user_selected", "user_ignored"):
            reasons.setdefault(uid, set()).add("user_choice")
        if uid not in reasons:
            continue
        bbox, center = opening_location(opening)
        current = ("topology_only" if uid in topology_ids else
                   "ignore" if classification.get("method") == "user_ignored" else opening.get("type"))
        questions.append({
            "id": f"opening:{uid}", "kind": "opening", "opening_id": uid,
            "fingerprint": opening_fingerprint(opening), "image_sha256": source_sha256,
            "image_size": [classified.get("meta", {}).get("width"),
                           classified.get("meta", {}).get("height")],
            "current": current, "bbox": bbox, "center": center,
            "topology_mask_use": (opening.get("topology_mask_use") is not False
                                  if uid in topology_ids else None),
            "reasons": sorted(reasons[uid]),
            "geometry": geometry.get(uid),
            "paired_with": paired_with.get(uid, []),
            "choices": opening_choices(opening),
            "severity": "error" if severity.get(uid) == 2 else "review",
        })
    questions.sort(key=lambda item: (item["severity"] != "error", item["opening_id"]))
    return questions[:MAX_ANSWERS]


def apply_review_decisions(classified, decisions, source_sha256):
    if not isinstance(decisions, dict) or decisions.get("version") != 1:
        raise ValueError("Unsupported review decisions format")
    if decisions.get("image_sha256") != source_sha256:
        raise ValueError("Review decisions belong to another image")
    answers = decisions.get("answers")
    if not isinstance(answers, list) or len(answers) > MAX_ANSWERS:
        raise ValueError("Invalid number of review answers")
    data = copy.deepcopy(classified)
    topology_only = data.get("topology_only_openings", [])
    unconfirmed = data.get("unconfirmed_openings", [])
    # Older saved answers can identify rejected annotations by their original polygon.
    inactive = topology_only + unconfirmed + [item for item in data.get("rejected_openings", [])
                                             if item.get("reject_reason") in
                                             (["dimension_endpoint"], ["repeated_area_unit"])]
    openings = data.get("doors", []) + data.get("windows", []) + data.get("passages", []) + inactive
    by_id = {opening.get("id"): opening for opening in openings}
    if len(by_id) != len(openings):
        raise ValueError("Opening IDs must be unique")
    selected = {}
    for answer in answers:
        if not isinstance(answer, dict):
            raise ValueError("Invalid review answer")
        if "room_id" in answer or "partition_id" in answer or "exterior_id" in answer:
            continue
        uid, choice = answer.get("opening_id"), answer.get("choice")
        if not isinstance(uid, int) or uid in selected or choice not in CHOICES:
            raise ValueError("Invalid or repeated opening choice")
        opening = by_id.get(uid)
        if opening is None or opening_fingerprint(opening) != answer.get("fingerprint"):
            raise ValueError("Review answer refers to a changed or missing opening")
        if choice not in opening_choices(opening):
            raise ValueError("Unsupported choice for this opening")
        selected[uid] = choice
    rejected = data.setdefault("rejected_openings", [])
    rejected[:] = [opening for opening in rejected if opening.get("id") not in selected]
    for uid, choice in selected.items():
        opening = by_id[uid]
        if opening.get("reject_reason") in (["dimension_endpoint"], ["repeated_area_unit"]):
            opening.pop("reject_reason")
        previous = copy.deepcopy(opening.get("classification"))
        opening["type"] = choice
        opening["classification"] = {
            "method": "user_ignored" if choice == "ignore" else "user_selected",
            "confirmed": False, "requires_review": False,
            "user_confirmed": True, "previous": previous,
            "source_class": opening.get("source_class"),
        }
        if choice == "ignore":
            rejected.append(opening)
    inactive_ids = {opening.get("id") for opening in inactive}
    accepted = [opening for opening in openings
                if opening["type"] != "ignore"
                and (opening.get("id") not in inactive_ids or opening.get("id") in selected)]
    data["doors"] = [opening for opening in accepted if opening["type"] == "door"]
    data["windows"] = [opening for opening in accepted if opening["type"] == "window"]
    data["passages"] = [opening for opening in accepted if opening["type"] == "open_passage"]
    data["unconfirmed_openings"] = [o for o in unconfirmed if o.get("id") not in selected]
    data["topology_only_openings"] = [opening for opening in topology_only
                                      if opening.get("id") not in selected]
    data["openings"] = accepted
    data["review_decisions"] = [{"opening_id": uid, "choice": choice}
                                for uid, choice in selected.items()]
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classified", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    classified = json.loads(args.classified.read_text(encoding="utf-8"))
    decisions = json.loads(args.decisions.read_text(encoding="utf-8"))
    try:
        reviewed = apply_review_decisions(classified, decisions, image_sha256(args.image))
    except ValueError as exc:
        print(f"REVIEW_DECISION_ERROR: {exc}", file=sys.stderr)
        return 3
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(reviewed, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Applied review choices: {len(reviewed['review_decisions'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
