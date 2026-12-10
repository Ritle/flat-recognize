import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from review_decisions import apply_review_decisions, make_review_questions
from validate_recognition import validate_recognition


def opening(uid, kind, x, review=False):
    return {"id": uid, "type": kind,
            "outer": [[x, 10], [x + 8, 10], [x + 8, 50], [x, 50]],
            "classification": {"method": "jamb_leaf_and_arc",
                               "requires_review": review}}


class ReviewDecisionsTest(unittest.TestCase):
    def setUp(self):
        self.classified = {"meta": {"width": 100, "height": 80},
                           "doors": [opening(1, "door", 10, True)],
                           "windows": [opening(2, "window", 40)],
                           "rejected_openings": []}
        self.quality = {"issues": [{"code": "opening_perpendicular_wall", "severity": "error",
                                    "opening_kind": "windows", "opening_index": 1}]}

    def test_questions_identify_low_confidence_and_bad_binding(self):
        questions = make_review_questions(self.classified, self.quality, "a" * 64)
        self.assertEqual([q["opening_id"] for q in questions], [2, 1])
        self.assertEqual(questions[0]["reasons"], ["opening_perpendicular_wall"])
        self.assertEqual(questions[0]["center"], [44, 30])
        self.assertEqual(questions[0]["image_size"], [100, 80])

    def test_existing_answer_can_restore_matching_dimension_tick(self):
        question = make_review_questions(self.classified, self.quality, "a" * 64)[0]
        tick = self.classified["windows"].pop()
        tick["reject_reason"] = ["dimension_endpoint"]
        self.classified["rejected_openings"].append(tick)
        payload = {"version": 1, "image_sha256": "a" * 64, "answers": []}
        self.assertFalse(apply_review_decisions(self.classified, payload, "a" * 64)["windows"])
        payload["answers"].append({"opening_id": 2, "fingerprint": question["fingerprint"], "choice": "window"})
        result = apply_review_decisions(self.classified, payload, "a" * 64)
        self.assertEqual([w["id"] for w in result["windows"]], [2])
        self.assertTrue(result["windows"][0]["classification"]["user_confirmed"])
        self.assertFalse(result["rejected_openings"])

    def test_export_overhang_question_uses_opening_id(self):
        quality = {"issues": [{"code": "opening_exceeds_segment", "severity": "error",
                               "element_uuid": "exported-window", "opening_kind": "windows",
                               "opening_index": 1, "opening_id": 2,
                               "overhang_cm": 25, "opening_width_cm": 100,
                               "wall_length_cm": 60, "wall_chain_length_cm": 110,
                               "wall_chain_overhang_cm": 0}]}
        questions = make_review_questions(self.classified, quality, "a" * 64)
        self.assertEqual(questions[0]["opening_id"], 2)
        self.assertEqual(questions[0]["reasons"], ["opening_exceeds_segment"])
        self.assertEqual(questions[0]["severity"], "error")
        self.assertEqual(questions[0]["geometry"]["wall_chain_overhang_cm"], 0)

        quality["issues"][0]["opening_id"] = 999
        self.assertEqual([q["opening_id"] for q in
                          make_review_questions(self.classified, quality, "a" * 64)], [1])

    def test_unplaced_opening_still_has_a_locatable_error_question(self):
        quality = {"issues": [{"code": "opening_unplaced", "severity": "error",
                               "opening_kind": "windows", "opening_id": 2}]}
        question = make_review_questions(self.classified, quality, "a" * 64)[0]
        self.assertEqual(question["opening_id"], 2)
        self.assertEqual(question["center"], [44, 30])
        self.assertEqual(question["severity"], "error")
        self.assertEqual(question["reasons"], ["opening_unplaced"])
        self.assertEqual(question["choices"], ["door", "window", "ignore"])

    def test_thick_window_question_keeps_geometry_reason_after_type_choice(self):
        recovered = {"method": "topology_recovered_thick_window", "requires_review": True}
        self.classified["windows"][0]["classification"] = recovered
        quality = {"issues": [{"code": "thick_window_geometry_unresolved",
                               "severity": "error", "opening_id": 2,
                               "opening_kind": "windows"}]}
        question = next(q for q in make_review_questions(self.classified, quality, "a" * 64)
                        if q["opening_id"] == 2)
        self.assertEqual(question["severity"], "error")
        self.assertEqual(question["reasons"], ["thick_window_geometry_unresolved",
                                               "topology_recovered_thick_window"])
        self.classified["windows"][0]["classification"] = {
            "method": "user_selected", "previous": recovered}
        question = next(q for q in make_review_questions(self.classified, quality, "a" * 64)
                        if q["opening_id"] == 2)
        self.assertIn("thick_window_geometry_unresolved", question["reasons"])

    def test_same_room_window_warning_becomes_actionable_question(self):
        rooms = {"rooms": [{"polygon": [[0, 0], [100, 0], [100, 80], [0, 80]]}],
                 "doors": [], "windows": self.classified["windows"],
                 "diagnostics": {"interior_window_filter": {
                     "ambiguous_windows": 1,
                     "ambiguous_candidates": [{"id": 2, "reason": "same_room_both_sides_weak_jamb_window"}]}}}
        quality = validate_recognition(rooms)
        self.assertEqual(quality["status"], "review")
        questions = make_review_questions(self.classified, quality, "a" * 64)
        window_question = next(q for q in questions if q["opening_id"] == 2)
        self.assertEqual(window_question["reasons"], ["same_room_window_ambiguous"])
        self.assertEqual(window_question["severity"], "review")
        self.assertEqual(window_question["choices"], ["door", "window", "ignore"])

    def test_parallel_window_warning_becomes_actionable_question(self):
        self.classified["windows"].append(opening(3, "window", 55))
        rooms = {"rooms": [{"polygon": [[0, 0], [100, 0], [100, 80], [0, 80]]}],
                 "doors": [], "windows": self.classified["windows"],
                 "diagnostics": {"interior_window_filter": {
                     "parallel_window_candidates": [
                         {"id": 2, "paired_with": [3], "jamb_support": [2, 0]}]}}}
        quality = validate_recognition(rooms)
        self.assertEqual(quality["status"], "review")
        questions = make_review_questions(self.classified, quality, "a" * 64)
        self.assertEqual([q["opening_id"] for q in questions], [1, 2])
        self.assertEqual(questions[1]["reasons"], ["parallel_window_ambiguous"])
        self.assertEqual(questions[1]["paired_with"], [3])

    def test_choices_change_classification_without_mutating_source(self):
        original = copy.deepcopy(self.classified)
        questions = make_review_questions(self.classified, self.quality, "a" * 64)
        payload = {"version": 1, "image_sha256": "a" * 64,
                   "answers": [{"opening_id": q["opening_id"],
                                "fingerprint": q["fingerprint"],
                                "choice": "ignore" if q["opening_id"] == 2 else "window"}
                               for q in questions]}
        reviewed = apply_review_decisions(self.classified, payload, "a" * 64)
        self.assertEqual(self.classified, original)
        self.assertEqual(reviewed["doors"], [])
        self.assertEqual([x["id"] for x in reviewed["windows"]], [1])
        self.assertEqual([x["id"] for x in reviewed["rejected_openings"]], [2])
        self.assertTrue(reviewed["windows"][0]["classification"]["user_confirmed"])
        self.assertEqual(len(make_review_questions(reviewed, {}, "a" * 64)), 2)

    def test_exterior_answers_do_not_become_opening_choices(self):
        result = apply_review_decisions(self.classified, {"version": 1, "image_sha256": "a" * 64,
            "answers": [{"exterior_id": 0, "choice": "confirm", "fingerprint": "exterior-hash"}]}, "a" * 64)
        self.assertEqual(result["windows"], self.classified["windows"])
        self.assertEqual(result["review_decisions"], [])

    def test_duplicate_window_layer_can_be_restored_or_ignored(self):
        layer = opening(3, "window", 55, True)
        layer["classification"] = {"method": "duplicate_parallel_window_layer",
                                   "requires_review": True, "paired_with": 2}
        self.classified["topology_only_openings"] = [layer]
        self.classified["rejected_openings"] = [copy.deepcopy(layer)]
        questions = make_review_questions(self.classified, self.quality, "a" * 64)
        question = next(item for item in questions if item["opening_id"] == 3)
        self.assertEqual(question["current"], "topology_only")
        self.assertEqual(question["paired_with"], [2])
        payload = {"version": 1, "image_sha256": "a" * 64,
                   "answers": [{"opening_id": 3, "fingerprint": question["fingerprint"],
                                "choice": "window"}]}
        restored = apply_review_decisions(self.classified, payload, "a" * 64)
        self.assertEqual([item["id"] for item in restored["windows"]], [2, 3])
        self.assertEqual(restored["topology_only_openings"], [])
        self.assertEqual(restored["rejected_openings"], [])
        payload["answers"][0]["choice"] = "ignore"
        ignored = apply_review_decisions(self.classified, payload, "a" * 64)
        self.assertEqual([item["id"] for item in ignored["windows"]], [2])
        self.assertEqual(ignored["topology_only_openings"], [])
        self.assertEqual([item["id"] for item in ignored["rejected_openings"]], [3])

    def test_one_sided_endcap_is_an_actionable_question(self):
        fragment = opening(3, "window", 55, True)
        fragment["classification"] = {"method": "one_sided_window_endcap",
                                      "requires_review": True, "paired_with": 2}
        self.classified["topology_only_openings"] = [fragment]
        question = next(item for item in make_review_questions(
            self.classified, self.quality, "a" * 64) if item["opening_id"] == 3)
        self.assertEqual(question["current"], "topology_only")
        self.assertEqual(question["reasons"], ["one_sided_window_endcap"])
        self.assertEqual(question["paired_with"], [2])

    def test_stale_and_repeated_choices_are_rejected(self):
        q = make_review_questions(self.classified, self.quality, "a" * 64)[0]
        answer = {"opening_id": q["opening_id"], "fingerprint": q["fingerprint"],
                  "choice": "door"}
        payload = {"version": 1, "image_sha256": "a" * 64, "answers": [answer]}
        with self.assertRaisesRegex(ValueError, "another image"):
            apply_review_decisions(self.classified, payload, "b" * 64)
        with self.assertRaisesRegex(ValueError, "repeated"):
            apply_review_decisions(self.classified, {**payload, "answers": [answer, answer]}, "a" * 64)
        with self.assertRaisesRegex(ValueError, "changed"):
            apply_review_decisions(self.classified,
                                   {**payload, "answers": [{**answer, "fingerprint": "stale"}]},
                                   "a" * 64)

    def test_room_choice_is_left_for_room_review_stage(self):
        payload = {"version": 1, "image_sha256": "a" * 64,
                   "answers": [{"room_id": 2, "fingerprint": "room-hash",
                                "choice": "ignore"}]}
        reviewed = apply_review_decisions(self.classified, payload, "a" * 64)
        self.assertEqual(reviewed["review_decisions"], [])
        self.assertEqual(len(reviewed["doors"]), 1)


if __name__ == "__main__":
    unittest.main()
