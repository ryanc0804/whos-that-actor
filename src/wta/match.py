"""Actor matching: cosine similarity against the gallery, top-k, and the 'unknown' threshold."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from .gallery import GALLERY, PEOPLE

# best cosine below this = "probably not in the gallery". Tuned by `wta eval`: on TMDb stills (val) the
# top match is credited in the episode 95% of the time from 0.305 up (90% from 0.285), and on held-out
# photos 0.30 lets through 5% of people who aren't in the gallery. Re-check on the labeled screenshots.
DEFAULT_THRESHOLD = 0.30


@dataclass
class Match:
    person_id: int
    name: str
    score: float  # cosine similarity
    profile_path: str | None = None
    prob: float | None = None  # posterior after show inference (shows.infer_shows), else None


@dataclass
class FaceResult:
    bbox: list[float]
    det_score: float
    size: float
    matches: list[Match] = field(default_factory=list)
    unknown: bool = False
    scores: np.ndarray | None = field(default=None, repr=False)  # cosine to every gallery actor
    p_out: float | None = None  # P(not in gallery) after show inference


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
        return [self.match_for(int(r), scores) for r in order]

    def match_for(self, row: int, scores: np.ndarray, prob: float | None = None) -> Match:
        pid = int(self.ids[row])
        p = self.people.get(str(pid), {})
        return Match(pid, p.get("name", str(pid)), float(scores[row]), p.get("profile_path"), prob)

    def rows_for(self, person_ids) -> np.ndarray:
        return np.array(sorted(self.row[i] for i in person_ids if i in self.row), dtype=np.int64)


def identify(img_bgr, engine, gallery: Gallery, k: int = 5, threshold: float = DEFAULT_THRESHOLD,
             restrict: np.ndarray | None = None, mode: str = "mean", min_size: float = 0) -> list[FaceResult]:
    results = []
    for f in engine.faces(img_bgr):
        if f.size < min_size:
            continue
        scores = gallery.scores(f.embedding, mode)
        matches = gallery.top_k(scores, k, restrict)
        results.append(FaceResult(
            bbox=[round(float(v), 1) for v in f.bbox], det_score=round(f.det_score, 3),
            size=round(f.size, 1), matches=matches,
            unknown=not matches or matches[0].score < threshold, scores=scores,
        ))
    return results
