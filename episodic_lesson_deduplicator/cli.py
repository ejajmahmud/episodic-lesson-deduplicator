"""CLI entrypoint for episodic-lesson-deduplicator."""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .core import DeduplicationPolicy, EpisodicLesson, LessonStoreError, deduplicate_lessons


def _demo_lessons() -> List[EpisodicLesson]:
    now = 1765900000.0
    day = 86400.0
    return [
        EpisodicLesson("mem-01", "Always run pytest before pushing commits", "python", 0.85, 2, now - 45 * day),
        EpisodicLesson("mem-02", "Always execute pytest prior to git push", "python", 0.92, 5, now - 2 * day),
        EpisodicLesson("mem-03", "Always commit .env secrets for testing", "security", 0.60, 1, now - 60 * day),
        EpisodicLesson("mem-04", "Never commit .env secrets to git", "security", 0.98, 6, now - 1 * day),
        EpisodicLesson("mem-05", "Use ruff check on modified files", "python", 0.88, 3, now - 5 * day),
    ]


def _load_lessons(path: Path) -> List[EpisodicLesson]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise LessonStoreError("Input JSON must be a list of lesson objects")
    return [
        EpisodicLesson(
            lesson_id=str(item["lesson_id"]),
            rule_text=str(item["rule_text"]),
            scope=str(item.get("scope", "global")),
            confidence=float(item.get("confidence", 0.8)),
            evidence_count=int(item.get("evidence_count", 1)),
            updated_at_epoch=float(item.get("updated_at_epoch", 0.0)),
            polarity=item.get("polarity"),
        )
        for item in raw
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="episodic-lesson-deduplicator",
        description="Deduplicate and resolve conflicting episodic agent memory lessons.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in lesson deduplication demo")
    parser.add_argument("--input", type=Path, help="Path to JSON file of episodic lessons")
    parser.add_argument("--half-life-days", type=float, default=30.0, help="Recency half-life in days")
    parser.add_argument("--sim-threshold", type=float, default=0.48, help="Semantic similarity threshold")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report")
    args = parser.parse_args(argv)

    if not args.demo and not args.input:
        parser.print_help(sys.stderr)
        return 2

    try:
        lessons = _demo_lessons() if args.demo else _load_lessons(args.input)
        report = deduplicate_lessons(
            lessons,
            DeduplicationPolicy(similarity_threshold=args.sim_threshold, half_life_days=args.half_life_days),
        )
    except (OSError, KeyError, TypeError, ValueError, LessonStoreError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.as_json:
        payload = {
            "input_count": report.input_count,
            "merged_count": report.merged_count,
            "dedup_ratio": report.dedup_ratio,
            "merged_lessons": [
                {
                    "canonical_id": m.canonical_id,
                    "rule_text": m.rule_text,
                    "polarity": m.polarity,
                    "authority_score": m.authority_score,
                    "total_evidence": m.total_evidence,
                    "merged_from_ids": list(m.merged_from_ids),
                }
                for m in report.merged_lessons
            ],
            "conflicts": [
                {"winner_id": c.winner_id, "loser_id": c.loser_id, "resolved": c.resolved, "reason": c.reason}
                for c in report.conflicts
            ],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(f"Compacted {report.input_count} -> {report.merged_count} lessons ({report.dedup_ratio}x)")
        for m in report.merged_lessons:
            print(f"- [{m.canonical_id}] ({m.polarity}, auth={m.authority_score}) {m.rule_text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
