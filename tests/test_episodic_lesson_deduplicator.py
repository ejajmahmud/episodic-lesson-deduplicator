"""Unit tests for episodic-lesson-deduplicator."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from episodic_lesson_deduplicator import (
    DeduplicationPolicy,
    EpisodicLesson,
    LessonStoreError,
    compute_authority_score,
    deduplicate_lessons,
)
from episodic_lesson_deduplicator.cli import main


class TestEpisodicLessonDeduplicator(unittest.TestCase):
    def test_merges_semantic_paraphrases(self):
        now = 1765900000.0
        lessons = [
            EpisodicLesson("l1", "Always run pytest before pushing commits", "py", 0.85, 2, now - 86400),
            EpisodicLesson("l2", "Always execute pytest prior to git push", "py", 0.90, 4, now),
        ]
        report = deduplicate_lessons(lessons, DeduplicationPolicy(reference_epoch=now))
        self.assertEqual(report.merged_count, 1)
        self.assertEqual(report.merged_lessons[0].total_evidence, 6)
        self.assertEqual(set(report.merged_lessons[0].merged_from_ids), {"l1", "l2"})

    def test_resolves_polarity_conflict_via_recency_and_confidence(self):
        now = 1765900000.0
        lessons = [
            EpisodicLesson("old", "Always commit env files to repo", "sec", 0.6, 1, now - 60 * 86400),
            EpisodicLesson("new", "Never commit env files to repo", "sec", 0.95, 5, now),
        ]
        report = deduplicate_lessons(lessons, DeduplicationPolicy(reference_epoch=now))
        self.assertEqual(len(report.conflicts), 1)
        self.assertTrue(report.conflicts[0].resolved)
        self.assertEqual(report.conflicts[0].winner_id, "new")
        self.assertEqual(report.merged_count, 1)

    def test_flags_close_polarity_tie_unresolved(self):
        now = 1765900000.0
        lessons = [
            EpisodicLesson("a", "Always cache user tokens in memory", "auth", 0.85, 2, now),
            EpisodicLesson("b", "Never cache user tokens in memory", "auth", 0.84, 2, now),
        ]
        report = deduplicate_lessons(lessons, DeduplicationPolicy(reference_epoch=now, conflict_tie_margin=0.15))
        self.assertEqual(len(report.conflicts), 1)
        self.assertFalse(report.conflicts[0].resolved)
        self.assertEqual(report.merged_count, 2)

    def test_respects_scope_isolation(self):
        now = 1765900000.0
        lessons = [
            EpisodicLesson("a", "Always run unit tests first", "python", 0.9, 1, now),
            EpisodicLesson("b", "Always run unit tests first", "rust", 0.9, 1, now),
        ]
        report = deduplicate_lessons(lessons, DeduplicationPolicy(require_same_scope=True))
        self.assertEqual(report.merged_count, 2)

    def test_authority_decay_decreases_with_age(self):
        now = 1765900000.0
        fresh = compute_authority_score(EpisodicLesson("f", "rule", updated_at_epoch=now), now, 30.0)
        stale = compute_authority_score(EpisodicLesson("s", "rule", updated_at_epoch=now - 60 * 86400), now, 30.0)
        self.assertGreater(fresh, stale * 3.0)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(LessonStoreError):
            deduplicate_lessons([])
        with self.assertRaises(LessonStoreError):
            deduplicate_lessons([EpisodicLesson("x", "a"), EpisodicLesson("x", "b")])

    def test_cli_demo_and_input(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--demo", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertLess(data["merged_count"], data["input_count"])

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "mem.json"
            p.write_text(json.dumps([
                {"lesson_id": "1", "rule_text": "Never force push main", "scope": "git"},
                {"lesson_id": "2", "rule_text": "Avoid force pushing to main branch", "scope": "git"},
            ]), encoding="utf-8")
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = main(["--input", str(p), "--json"])
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(buf2.getvalue())["merged_count"], 1)


if __name__ == "__main__":
    unittest.main()
