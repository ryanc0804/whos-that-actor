"""Actor matching: cosine similarity against the gallery, top-k, and the 'unknown' threshold."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from .gallery import GALLERY, PEOPLE

DEFAULT_THRESHOLD = 0.30  # placeholder until tuned on the screenshot test set


@dataclass
class Match:
    person_id: int
    name: str
    score: float  # cosine similarity
    profile_path: str | None = None


@dataclass
class FaceResult:
    bbox: list[float]
    det_score: float
    size: float
    matches: list[Match] = field(default_factory=list)
    unknown: bool = False


class Gallery:
    def __init__(self, gallery_path=GALLERY, people_path=PEOPLE):
        with np.load(gallery_path) as z:
            self.ids = z["person_ids"]
            self.templates = z["templates"]
            self.photo_emb = z["photo_emb"]
            self.photo_owner = z["photo_owner"]
        self.people = json.loads(people_path.read_text())
        self.row = {int(p): i for i, p in enumerate(self.ids)}
        # photo_owner is sorted, so each actor's photos are one contiguous block
        self._starts = np.flatnonzero(np.r_[True, np.diff(self.photo_owner) != 0])

    def __len__(self):
        return len(self.ids)

    def scores(self, emb: np.ndarray, mode: str = "mean") -> np.ndarray:
        """Similarity of one face to every actor. mode: 'mean' template, 'max' over the
        actor's photos, or 'both' (average of the two)."""
        s_mean = self.templates @ emb
        if mode == "mean":
            return s_mean
        s_max = np.maximum.reduceat(self.photo_emb @ emb, self._starts)
        return s_max if mode == "max" else 0.5 * (s_mean + s_max)

    def top_k(self, scores: np.ndarray, k: int = 5, restrict: np.ndarray | None = None) -> list[Match]:
        """restrict: optional array of gallery rows to search within (e.g. one show's cast)."""
        rows = np.arange(len(scores)) if restrict is None else restrict
        if len(rows) == 0:
            return []
        sub = scores[rows]
        order = rows[np.argsort(-sub)[:k]]
        out = []
        for r in order:
            pid = int(self.ids[r])
            p = self.people.get(str(pid), {})
            out.append(Match(pid, p.get("name", str(pid)), float(scores[r]), p.get("profile_path")))
        return out

    def rows_for(self, person_ids) -> np.ndarray:
        return np.array(sorted(self.row[i] for i in person_ids if i in self.row), dtype=np.int64)


def identify(img_bgr, engine, gallery: Gallery, k: int = 5, threshold: float = DEFAULT_THRESHOLD,
             restrict: np.ndarray | None = None, mode: str = "mean", min_size: float = 0) -> list[FaceResult]:
    results = []
    for f in engine.faces(img_bgr):
        if f.size < min_size:
            continue
        matches = gallery.top_k(gallery.scores(f.embedding, mode), k, restrict)
        results.append(FaceResult(
            bbox=[round(float(v), 1) for v in f.bbox], det_score=round(f.det_score, 3),
            size=round(f.size, 1), matches=matches,
            unknown=not matches or matches[0].score < threshold,
        ))
    return results
