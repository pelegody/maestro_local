"""Valid Director plans that the H3 contracts used to reject."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from services.director.contract_repair import apply_compact_source_physical_patch
from services.director.h3_dialogue import (
    _audio_policy_violations,
    compile_h3_vocal_contract,
    strip_h3_speech_sentences,
)
from services.director.source_contract import source_contract_issues
from services.director.planners.short_film import (
    _h3_subject_matches_manifest_speaker,
    _strip_silent_shot_speech,
)


def _silent_violations(prompt):
    return _audio_policy_violations(prompt, {}, dialogue_manifest_authoritative=True)


class DirectorFalseRejectionTests(unittest.TestCase):
    def test_place_names_are_not_speech(self):
        for prompt in (
            "Udum arrives in the Whispering Woods and spots the vines.",
            "Whispering woods at dusk.",
            "He walks through the Singing Bridge.",
        ):
            self.assertEqual(_silent_violations(prompt), [], prompt)
        for prompt in ("Udum is whispering to the fox.", "Dudash says hello."):
            self.assertTrue(_silent_violations(prompt), prompt)

    def test_silent_shot_drops_stale_speech_but_keeps_source_actions(self):
        shot = {
            "action_beats": ["They face each other", "Dudash says 'XKV Gateway' with urgency."],
            "causal_handoff": "The fox tells him \"Go. Now.\" and leaves. He reaches the arch.",
        }
        _strip_silent_shot_speech(shot)
        self.assertEqual(shot["action_beats"], ["They face each other"])
        self.assertEqual(shot["causal_handoff"], "He reaches the arch.")
        owned = {"source_event_ids": ["E1"], "action_beats": ["He tells a story."]}
        _strip_silent_shot_speech(owned)
        self.assertEqual(owned["action_beats"], ["He tells a story."])
        self.assertEqual(strip_h3_speech_sentences("No one speaks."), "No one speaks.")

    def test_line_equal_to_a_character_name_does_not_replace_the_name(self):
        beats = [
            {"speaker_id": "fairy", "spoken_text": "Halt.", "language": "English"},
            {"speaker_id": "dudash", "spoken_text": "Dudash", "language": "English"},
        ]
        subjects = [
            {"character_id": "dudash", "speaker_name": "Dudash"},
            {"character_id": "fairy", "speaker_name": "Fairy"},
        ]
        prompt, _ = compile_h3_vocal_contract(
            "Visible cast: Dudash; Fairy. They meet.", subjects, beats,
        )
        self.assertIn("Visible cast: Dudash; Fairy.", prompt)
        self.assertLess(prompt.index("Halt.</d>"), prompt.index("Dudash</d>"))

    def test_final_repair_omits_unsupported_changes_only_when_asked(self):
        rows = [{"subjects_on_screen": [{"character_id": "udum"}]}]
        patch = {
            "event_shots": {"E1": 1},
            "initial_facts": {"udum": {"grounded": "grounded"}},
            "event_transitions": {"E1": [{
                "subject_id": "udum", "predicate": "posture",
                "to_value": "crouching", "action": "drops to his knees",
            }]},
        }
        with self.assertRaises(ValueError):
            apply_compact_source_physical_patch(rows, patch)
        state = apply_compact_source_physical_patch(
            rows, patch, omit_unsupported=True,
        )[0]["physical_state"]
        self.assertEqual(state["transitions"], [])
        self.assertEqual(state["opening"], state["closing"])

    def test_numbered_characters_stay_separate(self):
        manifest = [{"speaker_name": "BIG MAN 1"}, {"speaker_name": "BIG MAN 2"}]
        subject = {"speaker_name": "BIG MAN 2"}
        self.assertFalse(_h3_subject_matches_manifest_speaker(subject, "BIG MAN 1", manifest))
        self.assertTrue(_h3_subject_matches_manifest_speaker(subject, "BIG MAN 2", manifest))

    def test_only_facts_the_source_can_prove_are_required(self):
        def issues(text, facts=()):
            state = {"opening": list(facts), "transitions": [], "closing": list(facts)}
            return source_contract_issues([{
                "source_event_ids": ["E1"], "physical_state": state,
                "subjects_on_screen": [{"character_id": "grey"}, {"character_id": "aviz"}],
            }], {"events": [{"event_id": "E1", "text": text}]})

        for text in (
            "grey wins her heart and carries her away",
            "grey carries aviz away",
            "quick glimpses of riding along a forest path",
            "grey dismounts",
        ):
            self.assertEqual(issues(text), [], text)
        self.assertTrue(issues("grey grips the rail"))
        self.assertTrue(issues("grey carries aviz away", [
            {"subject_id": "grey", "predicate": "contact", "value": "holding a sword"},
        ]))


if __name__ == "__main__":
    unittest.main()
