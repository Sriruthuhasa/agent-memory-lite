"""Long-term memory: facts recalled by meaning, recency and importance.

Score of a memory for a query::

    score = w_sim * cosine(query, memory)
          + w_recency * 0.5 ** (age_days / half_life_days)
          + w_importance * importance

Near-duplicate facts (cosine >= ``dedupe_threshold``) update the existing
memory instead of adding a copy.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterable

Embedder = Callable[[list[str]], list[list[float]]]
Filter = dict[str, Any] | Callable[["MemoryItem"], bool] | None

_WORDS = re.compile(r"\w+", re.UNICODE)
DAY = 86400.0

#: Words ignored by :class:`HashingEmbedder` (they add noise, not meaning).
STOPWORDS = frozenset(
    "a an and am are at be by can do does for i in is it keep me my of on or please "
    "that the this to user users was what which with you your".split()
)


class HashingEmbedder:
    """Offline embedder: hashed words + character trigrams, L2-normalised.

    Stopwords are dropped; trigrams make "allergy" close to "allergic".

    Good enough for tests, demos and small personal memories; swap in a real
    embedding model (OpenAI, Bedrock Titan, sentence-transformers) for quality.
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _index(self, feature: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "big")
        return h % self.dim, (1.0 if (h >> 63) & 1 else -1.0)

    def embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        words = [w for w in (w.lower() for w in _WORDS.findall(text)) if w not in STOPWORDS]
        for w in words:
            i, s = self._index("w:" + w)
            vec[i] += s
            padded = f"#{w}#"
            for j in range(len(padded) - 2):
                i, s = self._index("c:" + padded[j : j + 3])
                vec[i] += s
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec

    def __call__(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_one(t) for t in texts]


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity; 0.0 when either vector is all zeros.

    >>> round(cosine([1.0, 0.0], [1.0, 1.0]), 4)
    0.7071
    """
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


@dataclass
class MemoryItem:
    id: str
    text: str
    importance: float = 0.5
    meta: dict[str, Any] = field(default_factory=dict)
    created: float = 0.0
    updated: float = 0.0
    last_access: float = 0.0
    access_count: int = 0
    expires: float | None = None
    vector: list[float] = field(default_factory=list, repr=False)


@dataclass
class Recall:
    item: MemoryItem
    score: float
    similarity: float
    recency: float

    @property
    def text(self) -> str:
        return self.item.text

    def explain(self) -> str:
        return (
            f"{self.item.id}: {self.score:.3f} = sim {self.similarity:.3f}, "
            f"recency {self.recency:.3f}, importance {self.item.importance:.2f}"
        )


def _matches(item: MemoryItem, filters: Filter) -> bool:
    if filters is None:
        return True
    if callable(filters):
        return bool(filters(item))
    return all(item.meta.get(k) == v for k, v in filters.items())


class LongTermMemory:
    """Vector memory with recency decay, importance, TTL, dedupe and JSON persistence."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        *,
        half_life_days: float = 30.0,
        weights: tuple[float, float, float] = (1.0, 0.15, 0.15),
        dedupe_threshold: float | None = 0.92,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if half_life_days <= 0:
            raise ValueError("half_life_days must be > 0")
        self.embedder: Embedder = embedder or HashingEmbedder()
        self.half_life_days = half_life_days
        self.weights = weights
        self.dedupe_threshold = dedupe_threshold
        self.clock = clock
        self.items: dict[str, MemoryItem] = {}

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self):
        return iter(list(self.items.values()))

    def get(self, memory_id: str) -> MemoryItem | None:
        return self.items.get(memory_id)

    # -- writing ---------------------------------------------------------
    def remember(
        self,
        text: str,
        importance: float = 0.5,
        meta: dict[str, Any] | None = None,
        ttl_seconds: float | None = None,
        id: str | None = None,
    ) -> MemoryItem:
        """Store a fact. Returns the stored (or merged near-duplicate) item."""
        text = text.strip()
        if not text:
            raise ValueError("cannot remember empty text")
        if not 0.0 <= importance <= 1.0:
            raise ValueError("importance must be between 0 and 1")
        now = self.clock()
        vector = self.embedder([text])[0]
        expires = now + ttl_seconds if ttl_seconds is not None else None

        if id is None and self.dedupe_threshold is not None:
            dup = self._nearest(vector, meta)
            if dup is not None and cosine(vector, dup.vector) >= self.dedupe_threshold:
                dup.text, dup.vector, dup.updated = text, vector, now
                dup.importance = max(dup.importance, importance)
                dup.meta.update(meta or {})
                if expires is not None or dup.expires is not None:
                    dup.expires = None if expires is None else max(expires, dup.expires or 0.0)
                return dup

        item = MemoryItem(
            id=id or uuid.uuid4().hex[:12], text=text, importance=importance,
            meta=dict(meta or {}), created=now, updated=now, last_access=now,
            expires=expires, vector=vector,
        )
        self.items[item.id] = item
        return item

    def _nearest(self, vector: list[float], meta: dict[str, Any] | None) -> MemoryItem | None:
        scope = {k: v for k, v in (meta or {}).items() if k in ("user", "namespace")}
        best, best_sim = None, -1.0
        for item in self.items.values():
            if not _matches(item, scope):
                continue
            sim = cosine(vector, item.vector)
            if sim > best_sim:
                best, best_sim = item, sim
        return best

    def forget(self, memory_id: str) -> bool:
        return self.items.pop(memory_id, None) is not None

    def forget_where(self, filters: Filter) -> int:
        ids = [i.id for i in self.items.values() if _matches(i, filters)]
        for mid in ids:
            del self.items[mid]
        return len(ids)

    def prune_expired(self) -> int:
        now = self.clock()
        return self.forget_where(lambda i: i.expires is not None and i.expires <= now)

    # -- reading ---------------------------------------------------------
    def recall(
        self,
        query: str,
        k: int = 5,
        *,
        filters: Filter = None,
        min_similarity: float = 0.0,
        touch: bool = True,
    ) -> list[Recall]:
        """Top-``k`` memories for ``query``; expired items are skipped."""
        if k <= 0 or not self.items:
            return []
        now = self.clock()
        qv = self.embedder([query])[0]
        w_sim, w_rec, w_imp = self.weights
        results: list[Recall] = []
        for item in self.items.values():
            if item.expires is not None and item.expires <= now:
                continue
            if not _matches(item, filters):
                continue
            sim = cosine(qv, item.vector)
            if sim < min_similarity:
                continue
            age_days = max(0.0, now - item.updated) / DAY
            recency = 0.5 ** (age_days / self.half_life_days)
            score = w_sim * sim + w_rec * recency + w_imp * item.importance
            results.append(Recall(item, score, sim, recency))
        results.sort(key=lambda r: (-r.score, r.item.id))
        top = results[:k]
        if touch:
            for r in top:
                r.item.last_access = now
                r.item.access_count += 1
        return top

    # -- persistence -----------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {"version": 1, "items": [asdict(i) for i in self.items.values()]}

    def load_items(self, rows: Iterable[dict[str, Any]]) -> None:
        for row in rows:
            item = MemoryItem(**row)
            if not item.vector:
                item.vector = self.embedder([item.text])[0]
            self.items[item.id] = item

    def save(self, path: str) -> None:
        _atomic_write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: str, embedder: Embedder | None = None, **kwargs: Any) -> "LongTermMemory":
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        mem = cls(embedder, **kwargs)
        mem.load_items(data.get("items", []))
        return mem


def _atomic_write_json(path: str, data: Any) -> None:
    folder = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
