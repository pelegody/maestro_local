"""Inferred source events must not stop a music video that is otherwise planned."""

import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from services.director.music_narrative import (  # noqa: E402
    build_music_narrative_contract,
    music_narrative_row_issue,
    release_music_narrative_events,
)
from services.director.planners.music_video import MusicVideoPlanner  # noqa: E402


def events_of(source):
    return [
        (event["text"], event.get("actor_aliases"))
        for event in build_music_narrative_contract(source)["events"]
    ]


class SourceEventExtractionTests(unittest.TestCase):
    def test_directions_for_the_video_are_not_story_events(self):
        for source in (
            "Give it the feel of an iconic, tongue-in-cheek family sitcom opening, "
            "with energetic editing and visual storytelling synchronized to the attached audio.",
            "Give the video a retro look.",
            "Open it with a slow reveal of the city.",
            "Astley delivers the opening lines with a stiff poise.",
        ):
            with self.subTest(source=source):
                self.assertEqual(events_of(source), [])

    def test_story_after_a_direction_is_kept(self):
        self.assertEqual(
            events_of("Give it a retro look while the dragon lands on the castle."),
            [("lands on the castle", ["dragon"])],
        )
        self.assertEqual(
            events_of("Mira opens the door. The cook gives it to the waiter."),
            [("opens the door", ["mira"]), ("gives it to the waiter", ["cook"])],
        )

    def test_places_and_song_labels_are_not_actors(self):
        self.assertEqual(
            [actors for _text, actors in events_of(
                "bob spins fast on his office chair, falls into a trash can",
            )],
            [None, None],
        )
        self.assertEqual(
            events_of("a rap song about bob spinning in his office chair"),
            [("spinning in his office chair", None)],
        )
        self.assertEqual(
            events_of("In the forest the kitten climbs onto the dragon.")[0][1],
            ["kitten"],
        )


class SourceEventReleaseTests(unittest.TestCase):
    def setUp(self):
        self.contract = {"source": "", "events": [
            {"event_id": "M1", "text": "opens the door", "kind": "action", "actor_aliases": ["ghost"]},
            {"event_id": "M2", "text": "drops the lamp", "kind": "action", "actor_aliases": ["mira"]},
        ]}
        self.allocation = [{"event_id": "M1", "clip_index": 0}, {"event_id": "M2", "clip_index": 1}]

    def check(self, row, index):
        return music_narrative_row_issue(
            row, contract=self.contract, allocation=self.allocation, index=index,
        )

    def release(self, row, index):
        return [event["event_id"] for event in release_music_narrative_events(
            row, contract=self.contract, allocation=self.allocation, index=index,
        )]

    def test_only_the_blocking_event_is_released(self):
        row = {"video_prompt": "Mira opens the door.", "source_event_ids": ["M1"]}
        self.assertIn("requested actor 'ghost'", self.check(row, 0))
        self.assertEqual(self.release(row, 0), ["M1"])
        self.assertIsNone(self.check(row, 0))
        self.assertIsNotNone(self.check(
            {"video_prompt": "Mira waits.", "source_event_ids": ["M2"]}, 1,
        ))
        early = {"video_prompt": "Mira opens the door. Mira drops the lamp.", "source_event_ids": ["M1"]}
        self.assertIn("future music narrative event M2", self.check(early, 0))
        self.assertEqual(self.release(early, 0), ["M2"])

    def test_structural_problems_are_never_released(self):
        row = {"video_prompt": "Mira opens the door.", "source_event_ids": ["M2"]}
        self.assertEqual(self.release(row, 0), [])
        self.assertFalse(any("released" in event for event in self.contract["events"]))


class RepairExhaustionTests(unittest.TestCase):
    def run_batches(self, relax_row):
        planner = MusicVideoPlanner(llm_generate=lambda **_kwargs: "[]")
        self.calls = []

        def write(_batch, start, items, _previous):
            self.calls.append(start)
            return [{"index": start + offset} for offset in range(len(items))]

        return planner._run_checkpointed_json_batches(
            items=[0, 1, 2, 3], batch_size=4, checkpoint_key="rows",
            stage="test", progress_label="test", call_batch=write, repair_batch=write,
            row_validator=lambda index, _row, _prior: self.issues.get(index),
            repair_batch_size=2, repair_attempts=2, relax_row=relax_row,
        )

    def test_relaxed_row_is_accepted_and_planning_continues(self):
        self.issues = {1: "blocked"}

        def relax(index, row, _checkpoint):
            self.assertEqual(row, {"index": index})
            return self.issues.pop(index, None) is not None

        self.assertEqual([row["index"] for row in self.run_batches(relax)], [0, 1, 2, 3])

    def test_unrelaxable_row_still_fails_after_the_bounded_attempts(self):
        self.issues = {1: "blocked"}
        with self.assertRaisesRegex(RuntimeError, "could not produce usable shot plans"):
            self.run_batches(lambda *_args: False)
        self.assertEqual(self.calls, [0, 1, 1])

    def test_other_problem_gets_fresh_attempts_after_a_release(self):
        self.issues = {1: "narrative"}

        def relax(index, _row, _checkpoint):
            if self.issues[index] != "narrative":
                return False
            self.issues[index] = "missing cast"
            return True

        with self.assertRaisesRegex(RuntimeError, "missing cast"):
            self.run_batches(relax)
        self.assertEqual(self.calls, [0, 1, 1, 1, 1])


if __name__ == "__main__":
    unittest.main()
