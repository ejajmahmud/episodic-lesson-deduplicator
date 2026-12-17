"""Episodic Lesson Deduplicator: merges and resolves conflicting agent memory lessons."""
from .core import (
    ConflictRecord,
    DeduplicationPolicy,
    DeduplicationReport,
    EpisodicLesson,
    LessonStoreError,
    MergedLesson,
    compute_authority_score,
    deduplicate_lessons,
)

__version__ = "0.1.0"
__all__ = [
    "ConflictRecord",
    "DeduplicationPolicy",
    "DeduplicationReport",
    "EpisodicLesson",
    "LessonStoreError",
    "MergedLesson",
    "compute_authority_score",
    "deduplicate_lessons",
]
