"""Semantic token/bigram similarity, recency decay, and conflict resolution for episodic lessons."""
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple


class LessonStoreError(ValueError):
    """Raised when episodic lessons or deduplication parameters are invalid."""


@dataclass(frozen=True)
class DeduplicationPolicy:
    """Parameters governing similarity clustering, recency decay, and conflict tie-breaking."""

    similarity_threshold: float = 0.48
    half_life_days: float = 30.0
    conflict_tie_margin: float = 0.12
    reference_epoch: Optional[float] = None
    require_same_scope: bool = True


@dataclass(frozen=True)
class EpisodicLesson:
    """Single learned lesson stored in an agent's episodic memory."""

    lesson_id: str
    rule_text: str
    scope: str = "global"
    confidence: float = 0.8
    evidence_count: int = 1
    updated_at_epoch: float = 0.0
    polarity: Optional[str] = None


@dataclass(frozen=True)
class MergedLesson:
    """Canonical deduplicated lesson with combined evidence and source provenance."""

    canonical_id: str
    rule_text: str
    scope: str
    polarity: str
    authority_score: float
    total_evidence: int
    merged_from_ids: Tuple[str, ...]


@dataclass(frozen=True)
class ConflictRecord:
    """Recorded polarity conflict between two overlapping episodic lessons."""

    topic_tokens: Tuple[str, ...]
    winner_id: Optional[str]
    loser_id: Optional[str]
    resolved: bool
    reason: str


@dataclass(frozen=True)
class DeduplicationReport:
    """Output of episodic memory deduplication and conflict resolution."""

    input_count: int
    merged_count: int
    dedup_ratio: float
    merged_lessons: Tuple[MergedLesson, ...]
    conflicts: Tuple[ConflictRecord, ...]


_SYNONYMS: Dict[str, str] = {
    "execute": "run",
    "running": "run",
    "prior": "before",
    "commits": "commit",
    "pushing": "push",
    "secrets": "secret",
    "credentials": "secret",
    "apikey": "secret",
    "forbidden": "never",
    "prohibit": "never",
    "avoid": "never",
    "verify": "check",
    "validate": "check",
}
_STOPWORDS = {"the", "a", "an", "to", "in", "on", "of", "for", "and", "or", "with", "is", "are", "be", "that", "this"}
_POLARITY_STOP = {"always", "never", "not", "do", "must", "should", "prefer", "avoid"}
_TOKEN_RE = re.compile(r"[a-z0-9_.-]+")


def _infer_polarity(lesson: EpisodicLesson) -> str:
    if lesson.polarity in ("positive", "negative"):
        return lesson.polarity
    low = lesson.rule_text.lower()
    if re.search(r"\b(never|do not|don't|avoid|forbid|prohibit|must not)\b", low):
        return "negative"
    return "positive"


def _normalize_tokens(text: str) -> List[str]:
    raw = _TOKEN_RE.findall(text.lower())
    out: List[str] = []
    for tok in raw:
        t = _SYNONYMS.get(tok.strip("._-"), tok.strip("._-"))
        if len(t) > 1 and t not in _STOPWORDS and t not in _POLARITY_STOP:
            out.append(t)
    return out


def _feature_set(tokens: Sequence[str]) -> Set[str]:
    feats = set(tokens)
    for i in range(len(tokens) - 1):
        feats.add(f"{tokens[i]}_{tokens[i + 1]}")
    return feats


def _cosine_tf(a: Sequence[str], b: Sequence[str]) -> float:
    if not a or not b:
        return 0.0
    ca, cb = Counter(a), Counter(b)
    dot = sum(ca[k] * cb[k] for k in set(ca) & set(cb))
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return dot / (na * nb) if (na > 0 and nb > 0) else 0.0


def _semantic_similarity(text_a: str, text_b: str) -> float:
    ta = _normalize_tokens(text_a)
    tb = _normalize_tokens(text_b)
    fa, fb = _feature_set(ta), _feature_set(tb)
    if not fa or not fb:
        return 0.0
    jaccard = len(fa & fb) / float(len(fa | fb))
    cos = _cosine_tf(ta, tb)
    return 0.55 * cos + 0.45 * jaccard


def compute_authority_score(
    lesson: EpisodicLesson,
    reference_epoch: float,
    half_life_days: float = 30.0,
) -> float:
    """Score a lesson using confidence, log-scaled evidence count, and exponential recency decay."""
    if half_life_days <= 0:
        raise LessonStoreError("half_life_days must be positive")
    age_days = max(0.0, (reference_epoch - lesson.updated_at_epoch) / 86400.0)
    decay = math.exp(-math.log(2.0) * (age_days / half_life_days))
    evidence_boost = 1.0 + 0.25 * math.log1p(max(0, lesson.evidence_count))
    return round(lesson.confidence * decay * evidence_boost, 4)


def deduplicate_lessons(
    lessons: Sequence[EpisodicLesson],
    policy: Optional[DeduplicationPolicy] = None,
) -> DeduplicationReport:
    """Cluster near-duplicate episodic lessons, resolve polarity conflicts, and merge evidence."""
    if not lessons:
        raise LessonStoreError("lessons must be non-empty")
    cfg = policy or DeduplicationPolicy()
    if not (0.0 < cfg.similarity_threshold <= 1.0):
        raise LessonStoreError("similarity_threshold must be in (0, 1]")

    seen_ids: Set[str] = set()
    for l in lessons:
        if l.lesson_id in seen_ids:
            raise LessonStoreError(f"Duplicate lesson_id '{l.lesson_id}'")
        seen_ids.add(l.lesson_id)
        if not (0.0 <= l.confidence <= 1.0):
            raise LessonStoreError(f"Lesson '{l.lesson_id}' confidence must be in [0, 1]")

    ref_epoch = cfg.reference_epoch if cfg.reference_epoch is not None else max(l.updated_at_epoch for l in lessons)
    scored: List[Tuple[EpisodicLesson, float, str]] = [
        (l, compute_authority_score(l, ref_epoch, cfg.half_life_days), _infer_polarity(l))
        for l in lessons
    ]
    scored.sort(key=lambda item: (-item[1], item[0].lesson_id))

    clusters: List[List[Tuple[EpisodicLesson, float, str]]] = []
    for item in scored:
        lesson, _, _ = item
        placed = False
        for cluster in clusters:
            rep = cluster[0][0]
            if cfg.require_same_scope and lesson.scope != rep.scope:
                continue
            if _semantic_similarity(lesson.rule_text, rep.rule_text) >= cfg.similarity_threshold:
                cluster.append(item)
                placed = True
                break
        if not placed:
            clusters.append([item])

    merged_out: List[MergedLesson] = []
    conflicts: List[ConflictRecord] = []

    for cluster in clusters:
        pos_items = [x for x in cluster if x[2] == "positive"]
        neg_items = [x for x in cluster if x[2] == "negative"]

        if pos_items and neg_items:
            best_pos = max(pos_items, key=lambda x: x[1])
            best_neg = max(neg_items, key=lambda x: x[1])
            pos_total_auth = sum(x[1] for x in pos_items)
            neg_total_auth = sum(x[1] for x in neg_items)
            margin = abs(pos_total_auth - neg_total_auth)
            topic = tuple(_normalize_tokens(cluster[0][0].rule_text)[:5])

            if margin < cfg.conflict_tie_margin:
                conflicts.append(
                    ConflictRecord(
                        topic_tokens=topic,
                        winner_id=None,
                        loser_id=None,
                        resolved=False,
                        reason=f"Close polarity tie ({best_pos[0].lesson_id}={pos_total_auth:.3f} vs {best_neg[0].lesson_id}={neg_total_auth:.3f})",
                    )
                )
                for side_items, pol in ((pos_items, "positive"), (neg_items, "negative")):
                    lead = max(side_items, key=lambda x: x[1])
                    merged_out.append(
                        MergedLesson(
                            canonical_id=lead[0].lesson_id,
                            rule_text=lead[0].rule_text,
                            scope=lead[0].scope,
                            polarity=pol,
                            authority_score=lead[1],
                            total_evidence=sum(x[0].evidence_count for x in side_items),
                            merged_from_ids=tuple(x[0].lesson_id for x in side_items),
                        )
                    )
            else:
                if pos_total_auth > neg_total_auth:
                    win_items, lose_items, win_pol = pos_items, neg_items, "positive"
                else:
                    win_items, lose_items, win_pol = neg_items, pos_items, "negative"
                winner = max(win_items, key=lambda x: x[1])
                loser = max(lose_items, key=lambda x: x[1])
                conflicts.append(
                    ConflictRecord(
                        topic_tokens=topic,
                        winner_id=winner[0].lesson_id,
                        loser_id=loser[0].lesson_id,
                        resolved=True,
                        reason=f"Resolved by authority margin {margin:.3f} ({winner[0].lesson_id} supersedes {loser[0].lesson_id})",
                    )
                )
                merged_out.append(
                    MergedLesson(
                        canonical_id=winner[0].lesson_id,
                        rule_text=winner[0].rule_text,
                        scope=winner[0].scope,
                        polarity=win_pol,
                        authority_score=winner[1],
                        total_evidence=sum(x[0].evidence_count for x in win_items),
                        merged_from_ids=tuple(x[0].lesson_id for x in cluster),
                    )
                )
        else:
            lead = max(cluster, key=lambda x: x[1])
            merged_out.append(
                MergedLesson(
                    canonical_id=lead[0].lesson_id,
                    rule_text=lead[0].rule_text,
                    scope=lead[0].scope,
                    polarity=lead[2],
                    authority_score=lead[1],
                    total_evidence=sum(x[0].evidence_count for x in cluster),
                    merged_from_ids=tuple(x[0].lesson_id for x in cluster),
                )
            )

    ratio = round(len(lessons) / float(max(1, len(merged_out))), 2)
    return DeduplicationReport(
        input_count=len(lessons),
        merged_count=len(merged_out),
        dedup_ratio=ratio,
        merged_lessons=tuple(merged_out),
        conflicts=tuple(conflicts),
    )
