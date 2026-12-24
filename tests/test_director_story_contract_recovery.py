"""Regressions for fixed-shot H3 source ownership and physical-state recovery."""

import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from services.director.physical_continuity import validate_physical_state_sequence
from services.director.planners.short_film import (
    ShortFilmPlanner,
    _h3_blocking_issues,
    _h3_source_physical_patch_is_applicable,
)
from services.director.source_contract import source_contract_issues


def _source_contract():
    return {
        "revision": 1,
        "events": [{"event_id": "E1", "text": "A courier sits down"}],
        "audio_policy": {
            "generated_speech_allowed": True,
            "generated_music_allowed": True,
        },
    }


def _bad_state(index):
    state = {
        "opening": [
            {"subject_id": "char_0", "predicate": "grounded", "value": "grounded"},
        ],
        "transitions": [],
        "closing": [
            {"subject_id": "char_0", "predicate": "grounded", "value": "grounded"},
        ],
        "continuity": "independent" if index == 0 else "continuous",
    }
    if index == 0:
        state["transitions"] = [{
            "subject_id": "char_0",
            "predicate": "posture",
            "from_value": "standing",
            "to_value": "seated",
            "action": "Courier sits down",
        }]
    return state


def _shot(index, *, source_ids=True, broken_state=True, dialogue=False, title_prefix="Draft"):
    row = {
        "title": f"{title_prefix} shot {index + 1}",
        "duration_sec": 10,
        "scene_goal": "A courier settles into the room",
        "narrative_role": "setup" if index == 0 else "rising_action",
        "scene_type": "dialogue" if dialogue and index == 0 else "action",
        "continuity_strategy": "independent" if index == 0 else "continuous",
        "continuity_group": "courier_room",
        "story_scene_number": 1,
        "causal_handoff": "The courier enters the quiet room",
        "persistent_story_state": "The courier is sitting in the room",
        "physical_state": _bad_state(index) if broken_state else {
            "opening": [
                {"subject_id": "char_0", "predicate": "grounded", "value": "grounded"},
                {"subject_id": "char_0", "predicate": "posture", "value": "seated"},
            ],
            "transitions": [],
            "closing": [
                {"subject_id": "char_0", "predicate": "grounded", "value": "grounded"},
                {"subject_id": "char_0", "predicate": "posture", "value": "seated"},
            ],
            "continuity": "independent" if index == 0 else "continuous",
        },
        "subjects_on_screen": [{
            "visual_description": "An adult courier in a navy jacket",
            "character_id": "char_0",
            "speaker_name": "Courier",
            "position_or_relation": "center frame beside a chair",
            "wardrobe": "navy jacket, gray trousers, black shoes",
        }],
        "spatial_setup": "The courier stands beside a chair in a quiet room",
        "environment": "A quiet room in a short film",
        "visual_style": "Natural cinematic realism",
        "lighting": "Soft window light",
        "mood": "Quiet and focused",
        "action_beats": ["The courier sits down" if index == 0 else "The courier looks across the room"],
        "dialogue_beats": [],
        "camera_plan": {
            "framing": "medium shot",
            "movement": "static",
            "movement_intensity": "none",
        },
        "audio_plan": {
            "mode": "ambient_only",
            "ambience": "Quiet room tone",
            "effects": [],
            "timing_anchor": "video",
            "lip_sync_critical": False,
        },
        "ending_beat": "The courier settles into the chair",
        "closing_blocking": "The courier sits at center frame",
        "video_prompt": "The courier sits down beside a chair.",
        "multishot": False,
        "window_prompts": [],
    }
    if source_ids:
        row["source_event_ids"] = ["E1"]
    if dialogue and index == 0:
        row["dialogue_beats"] = [{
            "speaker_id": "char_0",
            "spoken_text": "Ready.",
            "language": "English",
            "delivery": "quietly",
            "physical_cue": "The courier settles back in the chair",
            "priority": "high",
        }]
        row["video_prompt"] += " <d>[English] Ready.</d>"
        row["audio_plan"] = {
            "mode": "dialogue_driven",
            "ambience": "Quiet room tone",
            "effects": [],
            "timing_anchor": "audio",
            "lip_sync_critical": True,
        }
    return row


def _three_shots(**kwargs):
    return [_shot(index, **kwargs) for index in range(3)]


def _compact_patch():
    return {
        "event_shots": {"E1": 1},
        "initial_facts": [
            {"subject_id": "char_0", "predicate": "grounded", "value": "grounded"},
            {"subject_id": "char_0", "predicate": "posture", "value": "standing"},
        ],
        "event_transitions": {
            "E1": [{
                "subject_id": "char_0",
                "predicate": "posture",
                "to_value": "seated",
                "action": "The courier sits down",
            }],
        },
    }


class _SequencePlanner(ShortFilmPlanner):
    def __init__(self, responses):
        super().__init__(llm_generate=lambda **kwargs: "")
        self.responses = list(responses)
        self.calls = []
        self._uses_generated_shot_images = False
        self._video_model = "minimax_h3"

    def _call_llm_json(self, **kwargs):
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return copy.deepcopy(response)


def _plan(planner, rows, *, manifest=None, blueprint=None):
    return planner._plan_story_h3_native(
        story_description="A courier sits down.",
        screenplay="COURIER\nReady." if manifest else "A courier sits down.",
        screenplay_dialogue_manifest=manifest,
        story_continuity_blueprint=blueprint,
        reference_image_path=None,
        char_profiles=[],
        has_reference=False,
        target_duration=30,
        fps=24,
        frames_steps=17,
        frames_minimum=124,
        frames_maximum=345,
        require_source_contract=False,
    )


class DirectorStoryContractRecoveryTests(unittest.TestCase):
    def test_restored_visible_cast_is_included_before_compact_repair_retries(self):
        for rejected_attempts in (0, 1):
            with self.subTest(rejected_attempts=rejected_attempts):
                rows = _three_shots()
                rows[0]["subjects_on_screen"].append({
                    "character_id": "bystander",
                    "speaker_name": "Bystander",
                    "visual_description": "An adult bystander in a gray coat",
                })
                for row in rows:
                    row["spatial_setup"] = "Courier stands beside Bystander."
                patch = _compact_patch()
                carried_fact = {
                    "subject_id": "bystander",
                    "predicate": "grounded",
                    "value": "grounded",
                }
                patch["initial_facts"].append(carried_fact)
                rejected = copy.deepcopy(patch)
                rejected["event_shots"]["E1"] = 4
                planner = _SequencePlanner([
                    rows, *[rejected] * rejected_attempts, patch,
                ])

                shots, _ = _plan(planner, rows, manifest=[])

                self.assertEqual(len(planner.calls), 2 + rejected_attempts)
                self.assertEqual(len(shots), 3)
                for shot in shots:
                    for endpoint in ("opening", "closing"):
                        self.assertIn(
                            carried_fact,
                            shot.metadata["physical_state"][endpoint],
                        )

    def test_final_story_cast_changes_use_remaining_contract_repair_budget(self):
        rows = _three_shots(broken_state=False)
        rows[0]["subjects_on_screen"].append({
            "character_id": "bystander",
            "speaker_name": "Bystander",
            "visual_description": "An adult bystander in a gray coat",
        })
        carried_fact = {
            "subject_id": "bystander",
            "predicate": "grounded",
            "value": "grounded",
        }
        for endpoint in ("opening", "closing"):
            rows[0]["physical_state"][endpoint].append(copy.deepcopy(carried_fact))
        for row in rows[1:]:
            row["source_event_ids"] = []
        patch = _compact_patch()
        patch["initial_facts"].append(carried_fact)
        planner = _SequencePlanner([rows, patch])

        shots, _ = _plan(planner, rows, manifest=[], blueprint=[{
            "opening_cause": "The courier arrives.",
            "outgoing_handoff": "Bystander watches the courier.",
        }])

        self.assertEqual(len(planner.calls), 2)
        self.assertEqual(len(shots), 3)
        for endpoint in ("opening", "closing"):
            self.assertIn(carried_fact, shots[2].metadata["physical_state"][endpoint])
        self.assertIn("bystander grounded: grounded", shots[2].video_prompt)

    def test_retry_gets_all_unsupported_missing_facts_without_changing_the_story(self):
        rows = _three_shots()
        contract = {
            "revision": 1,
            "events": [
                {"event_id": "E1", "text": "The courier walks down the street"},
                {"event_id": "E2", "text": "steal a car"},
                {"event_id": "E3", "text": "take Passenger on a bike"},
            ],
        }
        rows[2]["subjects_on_screen"].append({
            "character_id": "passenger", "speaker_name": "Passenger",
        })
        for row in rows:
            row["_director_source_contract"] = contract
        original = copy.deepcopy(rows)
        proposal = {
            "event_shots": {"E1": 1, "E2": 2, "E3": 3},
            "initial_facts": [{
                "subject_id": "char_0", "predicate": "grounded", "value": "grounded",
            }],
            "event_transitions": {
                "E1": [],
                "E2": [{
                    "subject_id": "char_0", "predicate": "support",
                    "to_value": "car seat", "action": "jumps into the car seat",
                }],
                "E3": [{
                    "subject_id": "passenger", "predicate": "support",
                    "to_value": "rear bike peg", "action": "climbs onto the rear bike peg",
                }],
            },
        }
        corrected = copy.deepcopy(proposal)
        corrected["event_transitions"] = {"E1": [], "E2": [], "E3": []}
        planner = _SequencePlanner([proposal, corrected])

        repaired, requests_used = planner._repair_h3_source_physical_plan(
            rows, contract, ["Invalid physical state"],
            planner_token_budget=4096, request_budget=2,
        )

        self.assertEqual(requests_used, 2)
        context = json.loads(planner.calls[1]["user_prompt"].split("REPAIR CONTEXT:\n")[1])
        feedback = "\n".join(context["validation_issues"])
        self.assertIn("unknown physical fact key char_0 support", feedback)
        self.assertIn("unknown physical fact key passenger support", feedback)
        self.assertIn("exact source event 'E2'", feedback)
        self.assertIn("exact source event 'E3'", feedback)
        self.assertIn("omit", feedback)
        self.assertEqual(
            source_contract_issues(repaired, contract, require_ids=True)
            + validate_physical_state_sequence(repaired),
            [],
        )
        self.assertEqual([row["source_event_ids"] for row in repaired], [
            ["E1"], ["E2"], ["E3"],
        ])
        for before, after in zip(original, repaired):
            for key, value in before.items():
                if key not in {"source_event_ids", "physical_state"}:
                    self.assertEqual(after[key], value, key)
        self.assertEqual(rows, original)

    def test_fixed_shot_gate_excludes_authored_dialogue_motion_errors(self):
        self.assertFalse(_h3_source_physical_patch_is_applicable([
            "Shot 1: dialogue-bearing video_prompt omits assigned source motion (boarding)",
        ]))
        self.assertFalse(_h3_source_physical_patch_is_applicable([
            "Shot 1: dialogue-bearing video_prompt omits assigned source prop operation (draw: sword)",
        ]))
        self.assertTrue(_h3_source_physical_patch_is_applicable([
            "Source actions must be allocated exactly once in source order",
            "Shot 1 transition 1 for 'char_0 posture' has no opening/current fact",
        ]))

    def test_silent_repair_orders_all_events_before_replaying_posture(self):
        rows = _three_shots()
        contract = _source_contract()
        contract["events"].extend([
            {"event_id": "E2", "text": "The clock ticks."},
            {"event_id": "E3", "text": "Rain falls."},
        ])
        proposal = _compact_patch()
        proposal["event_shots"] = {"E1": 2, "E2": 1, "E3": 3}
        proposal["event_transitions"].update(E2=[], E3=[])
        repaired, used = _SequencePlanner([proposal])._repair_h3_source_physical_plan(
            rows, contract, source_contract_issues(rows, contract),
            planner_token_budget=4096, request_budget=1,
        )
        self.assertEqual(used, 1)
        self.assertEqual([r["source_event_ids"] for r in repaired], [["E1"], ["E2"], ["E3"]])
        self.assertEqual(repaired[1]["physical_state"]["opening"][-1]["value"], "seated")
        self.assertFalse(validate_physical_state_sequence(repaired))

    def test_fixed_shot_patch_repairs_repeated_e1_and_replays_posture_across_three_shots(self):
        rows = _three_shots()
        original = copy.deepcopy(rows)
        contract = _source_contract()
        issues = source_contract_issues(rows, contract, require_ids=True)
        issues.extend(validate_physical_state_sequence(rows))
        planner = _SequencePlanner([_compact_patch()])

        repaired, request_count = planner._repair_h3_source_physical_plan(
            rows,
            contract,
            issues,
            planner_token_budget=4096,
            request_budget=2,
        )

        self.assertEqual(request_count, 1)
        self.assertEqual(
            [event_id for row in repaired for event_id in row["source_event_ids"]],
            ["E1"],
        )
        self.assertEqual(repaired[0]["physical_state"]["opening"][-1]["value"], "standing")
        self.assertEqual(repaired[0]["physical_state"]["transitions"][0]["to_value"], "seated")
        self.assertEqual(repaired[0]["physical_state"]["closing"][-1]["value"], "seated")
        for row in repaired[1:]:
            self.assertEqual(row["physical_state"]["opening"][-1]["value"], "seated")
            self.assertEqual(row["physical_state"]["closing"][-1]["value"], "seated")
        self.assertEqual(
            source_contract_issues(repaired, contract, require_ids=True)
            + validate_physical_state_sequence(repaired),
            [],
        )
        for before, after in zip(original, repaired):
            for key in set(before) | set(after):
                if key not in {"source_event_ids", "physical_state", "_director_transition_event_ids"}:
                    self.assertEqual(after.get(key), before.get(key), key)
        self.assertEqual(len(planner.calls), 1)
        self.assertEqual(planner.calls[0]["max_tokens"], 4096)
        self.assertEqual(planner.calls[0]["image_paths"], [])

    def test_speech_allowed_optional_id_plan_uses_patch_and_preserves_dialogue(self):
        rows = _three_shots(dialogue=True)
        planner = _SequencePlanner([rows, _compact_patch()])
        manifest = [{"speaker_name": "Courier", "spoken_text": "Ready."}]

        shots, _ = _plan(planner, rows, manifest=manifest)

        self.assertEqual(len(planner.calls), 2)
        self.assertIn("event_shots", planner.calls[1]["json_schema"]["properties"])
        self.assertEqual(shots[0].dialogue_beats[0].spoken_text, "Ready.")
        self.assertIn("Ready.", shots[0].video_prompt)
        self.assertEqual(shots[0].metadata["source_event_ids"], ["E1"])
        self.assertEqual([shot.metadata["source_event_ids"] for shot in shots[1:]], [[], []])
        self.assertEqual(shots[0].metadata["title"], "Draft shot 1")

    def test_leftover_contract_error_after_full_plan_repair_gets_one_focused_recovery(self):
        incomplete = [_shot(0), _shot(1)]
        # The first response opted into source ownership, but the whole-plan
        # repair drops those optional IDs. The original opt-in must survive so
        # the final focused recovery still restores ownership metadata.
        rewritten = _three_shots(source_ids=False, title_prefix="Rewritten")
        planner = _SequencePlanner([incomplete, rewritten, _compact_patch()])

        shots, _ = _plan(planner, incomplete, manifest=[])

        self.assertEqual(len(planner.calls), 3)
        self.assertEqual(planner.calls[1]["json_schema"]["type"], "array")
        self.assertIn("event_shots", planner.calls[2]["json_schema"]["properties"])
        self.assertEqual([shot.metadata["title"] for shot in shots], [
            "Rewritten shot 1", "Rewritten shot 2", "Rewritten shot 3",
        ])
        self.assertEqual(
            [event_id for shot in shots for event_id in shot.metadata["source_event_ids"]],
            ["E1"],
        )
        self.assertEqual(shots[2].metadata["physical_state"]["opening"][-1]["value"], "seated")

    def test_two_invalid_compact_proposals_remain_a_failure(self):
        invalid = _compact_patch()
        invalid["event_shots"]["E1"] = 4
        planner = _SequencePlanner([invalid, invalid])
        rows = _three_shots()
        issues = ["Source actions must be allocated exactly once in source order"]

        with self.assertRaisesRegex(RuntimeError, "could not repair the source/physical contract"):
            planner._repair_h3_source_physical_plan(
                rows,
                _source_contract(),
                issues,
                planner_token_budget=4096,
                request_budget=2,
            )

        self.assertEqual(len(planner.calls), 2)

    def test_legacy_plan_without_source_ids_does_not_use_focused_patch(self):
        initial = _three_shots(source_ids=False, broken_state=True)
        repaired = _three_shots(source_ids=False, broken_state=False, title_prefix="Legacy")
        planner = _SequencePlanner([initial, repaired])

        shots, _ = _plan(planner, initial, manifest=[])

        self.assertEqual(len(planner.calls), 2)
        self.assertEqual(planner.calls[1]["json_schema"]["type"], "array")
        self.assertTrue(all(shot.metadata["source_event_ids"] is None for shot in shots))

    def test_issue197_invalid_grounded_values_are_repaired_before_dialogue(self):
        rows = _three_shots(source_ids=False, broken_state=False, dialogue=True)
        rows[0]["physical_state"]["opening"][0]["value"] = "sitting on the chair"
        rows[0]["physical_state"]["closing"][0]["value"] = "seated"
        original = copy.deepcopy(rows)
        planner = _SequencePlanner([rows, {
            "shot_1_opening_1_value": "grounded",
            "shot_1_closing_1_value": "grounded",
        }])

        shots, _ = _plan(planner, rows, manifest=[{
            "speaker_name": "Courier", "spoken_text": "Ready.",
        }])

        self.assertEqual(len(planner.calls), 2)
        self.assertEqual(planner.calls[1]["max_tokens"], 512)
        self.assertEqual(planner.calls[1]["image_paths"], [])
        self.assertEqual(shots[0].dialogue_beats[0].spoken_text, "Ready.")
        self.assertIn("Ready.", shots[0].video_prompt)
        self.assertEqual(shots[0].metadata["physical_state"]["opening"][0]["value"], "grounded")
        self.assertTrue(all(shot.metadata["source_event_ids"] is None for shot in shots))
        self.assertEqual(rows, original)

    def test_issue197_grounded_repair_also_runs_after_whole_plan_repair(self):
        incomplete = [_shot(0, source_ids=False), _shot(1, source_ids=False)]
        rewritten = _three_shots(source_ids=False, broken_state=False, dialogue=True)
        rewritten[0]["physical_state"]["opening"][0]["value"] = "sitting on the chair"
        planner = _SequencePlanner([incomplete, rewritten, {
            "shot_1_opening_1_value": "grounded",
        }])

        shots, _ = _plan(planner, incomplete, manifest=[{
            "speaker_name": "Courier", "spoken_text": "Ready.",
        }])

        self.assertEqual(len(planner.calls), 3)
        self.assertEqual(planner.calls[1]["json_schema"]["type"], "array")
        self.assertEqual(planner.calls[2]["json_schema"]["type"], "object")
        self.assertEqual(shots[0].dialogue_beats[0].spoken_text, "Ready.")
        self.assertEqual(shots[0].metadata["physical_state"]["opening"][0]["value"], "grounded")

    def test_issue197_unresolved_enum_repair_is_bounded_and_never_installed(self):
        rows = _three_shots(source_ids=False, broken_state=False)
        rows[0]["physical_state"]["opening"][0]["value"] = "seated"
        original = copy.deepcopy(rows)
        unresolved = {"shot_1_opening_1_value": "unresolved"}
        planner = _SequencePlanner([rows, unresolved, unresolved])

        with self.assertRaisesRegex(RuntimeError, "could not repair invalid physical-state values"):
            _plan(planner, rows, manifest=[])

        self.assertEqual(len(planner.calls), 3)
        self.assertIn("remains unresolved", planner.calls[2]["user_prompt"])
        self.assertEqual(rows, original)

    def test_issue197_repairs_share_budget_across_initial_and_rewritten_plans(self):
        rows = _three_shots(source_ids=False)  # Also has a posture sequence issue.
        rows[0]["physical_state"]["opening"][0]["value"] = "standing on the floor"
        rewritten = _three_shots(source_ids=False, broken_state=False)
        rewritten[0]["physical_state"]["opening"][0]["value"] = "seated"
        patch = {"shot_1_opening_1_value": "grounded"}
        planner = _SequencePlanner([rows, patch, rewritten, patch])

        shots, _ = _plan(planner, rows, manifest=[])

        self.assertEqual(len(planner.calls), 4)
        self.assertEqual(len(shots), 3)
        self.assertEqual(shots[0].metadata["physical_state"]["opening"][0]["value"], "grounded")

    def test_issue197_spent_metadata_budget_does_not_reset_after_whole_plan_repair(self):
        rows = _three_shots(source_ids=False)
        rows[0]["physical_state"]["opening"][0]["value"] = "standing on the floor"
        rewritten = _three_shots(source_ids=False, broken_state=False)
        rewritten[0]["physical_state"]["opening"][0]["value"] = "seated"
        planner = _SequencePlanner([
            rows, {"shot_1_opening_1_value": "unresolved"},
            {"shot_1_opening_1_value": "grounded"}, rewritten,
        ])

        with self.assertRaisesRegex(RuntimeError, "bounded metadata repair"):
            _plan(planner, rows, manifest=[])

        self.assertEqual(len(planner.calls), 4)

    def test_issue197_other_malformed_state_is_not_reported_as_dialogue_failure(self):
        rows = _three_shots(source_ids=False, broken_state=False)
        rows[0]["physical_state"]["opening"][0]["predicate"] = "unsupported_predicate"
        planner = _SequencePlanner([rows, rows])

        with self.assertRaisesRegex(RuntimeError, "contains invalid physical state") as raised:
            _plan(planner, rows, manifest=[{
                "speaker_name": "Courier", "spoken_text": "Ready.",
            }])

        self.assertNotIn("could not accept the locked screenplay dialogue", str(raised.exception))
        self.assertEqual(len(planner.calls), 2)

    def test_issue197_enum_repair_does_not_bypass_a_missing_landing_transition(self):
        rows = _three_shots(source_ids=False, broken_state=False)
        rows[0]["physical_state"]["opening"][0]["value"] = "in flight"
        rewritten = copy.deepcopy(rows)
        rewritten[0]["physical_state"]["opening"][0]["value"] = "airborne"
        planner = _SequencePlanner([
            rows, {"shot_1_opening_1_value": "airborne"}, rewritten,
        ])

        with self.assertRaisesRegex(RuntimeError, "H3 story/physical plan did not validate"):
            _plan(planner, rows, manifest=[])

        self.assertEqual(len(planner.calls), 3)

    def test_portrait_mode_preserves_dialogue_and_skips_pose_repair(self):
        rows = _three_shots(source_ids=False, broken_state=False, dialogue=True)
        for endpoint in ("opening", "closing"):
            rows[1]["physical_state"][endpoint][1]["value"] = "standing"
        issues = validate_physical_state_sequence(rows)
        self.assertTrue(issues)
        self.assertEqual(_h3_blocking_issues(issues, False), issues)
        planner = _SequencePlanner([rows])
        planner._yutam_mode = True
        planner._identity_portraits = [{"type": "image", "character_name": "Courier"}]
        shots, _ = _plan(planner, rows, manifest=[{
            "speaker_name": "Courier", "spoken_text": "Ready.",
        }])
        self.assertEqual(len(planner.calls), 1)
        self.assertEqual(shots[0].subjects_on_screen[0].visual_description, "Courier")
        self.assertEqual(shots[0].dialogue_beats[0].spoken_text, "Ready.")

    def test_camera_false_positive_does_not_disable_real_prop_checks(self):
        prefix = "Shot 3: dialogue-bearing video_prompt omits assigned source prop operation "
        real = prefix + "(open: door); repair its authored action/speech order"
        camera = prefix + "(close: narrates); repair its authored action/speech order"
        self.assertEqual(_h3_blocking_issues([camera, real], True), [real])

    def test_valid_state_does_not_add_an_enum_repair_call(self):
        rows = _three_shots(source_ids=False, broken_state=False, dialogue=True)
        planner = _SequencePlanner([rows])

        shots, _ = _plan(planner, rows, manifest=[{
            "speaker_name": "Courier", "spoken_text": "Ready.",
        }])

        self.assertEqual(len(planner.calls), 1)
        self.assertEqual(shots[0].dialogue_beats[0].spoken_text, "Ready.")


if __name__ == "__main__":
    unittest.main()
