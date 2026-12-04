"""Actor matching: cosine similarity against the gallery, top-k, and the 'unknown' threshold.

Every face embedding and every gallery template is L2-normalized, so a matrix-vector product gives the
cosine similarity of one face to all actors at once. The highest-scoring actors are the candidates; a
face whose best score is below the threshold is flagged as probably not in the gallery. shows.py later
re-ranks these candidates using the show the screenshot most likely comes from.
"""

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
    """One candidate actor for a face.

    Attributes:
        person_id: TMDb person id.
        name: actor's name (the id as a string if people.json has no name for them).
        score: similarity from Gallery.scores (cosine to the actor's template in the default 'mean'
            mode), in [-1, 1]. Show inference never changes it.
        profile_path: TMDb path of the actor's main profile photo (e.g. "/abc.jpg"), or None.
        prob: posterior probability that the face is this actor, set by shows.infer_shows when it
            re-ranks the face; None otherwise.
    """

    person_id: int
    name: str
    score: float  # cosine similarity
    profile_path: str | None = None
    prob: float | None = None  # posterior after show inference (shows.infer_shows), else None


@dataclass
class FaceResult:
    """Matching result for one detected face.

    Attributes:
        bbox: [x1, y1, x2, y2] face box in image pixels.
        det_score: detector confidence in [0, 1].
        size: shorter side of the box in pixels (faces.Face.size).
        matches: top-k candidate actors, best first. Ordered by cosine score after identify(), by
            posterior probability after shows.infer_shows re-ranks the face.
        unknown: True if the face is probably not in the gallery: best cosine below the threshold
            (identify), or best actor less likely than "not in gallery" (after re-ranking).
        scores: (G,) float32 similarity (Gallery.scores) to every gallery actor, indexed by gallery row.
            Kept so shows.py can compute a distribution over all actors, not only the top k.
        p_out: probability that the face is someone not in the gallery, set by shows.infer_shows when
            it re-ranks the face; None otherwise.
    """

    bbox: list[float]
    det_score: float
    size: float
    matches: list[Match] = field(default_factory=list)
    unknown: bool = False
    scores: np.ndarray | None = field(default=None, repr=False)  # cosine to every gallery actor
    p_out: float | None = None  # P(not in gallery) after show inference


class Gallery:
    """The actor gallery built by gallery.assemble(), loaded into memory for matching.

    Actors are addressed by "row" (0..G-1), their position in the arrays below.

    Attributes:
        ids: (G,) int64 TMDb person id of each row.
        templates: (G, 512) float32 L2-normalized template (cleaned mean embedding) per actor.
        photo_emb: (P, 512) float32 L2-normalized embedding of every photo kept for a template.
        photo_owner: (P,) int32 row of the actor each photo belongs to, sorted ascending.
        people: people.json contents: str(person_id) -> record with "name", "profile_path",
            "credits" (see gallery._person_record).
        row: TMDb person id -> gallery row.
    """

    def __init__(self, gallery_path=GALLERY, people_path=PEOPLE):
        """Load the gallery arrays and actor metadata.

        Args:
            gallery_path: gallery.npz written by gallery.assemble().
            people_path: people.json written by gallery.fetch() (a pathlib.Path).
        """
        with np.load(gallery_path) as z:
            self.ids = z["person_ids"]
            self.templates = z["templates"]
            self.photo_emb = z["photo_emb"]
            self.photo_owner = z["photo_owner"]
        self.people = json.loads(people_path.read_text())
        self.row = {int(p): i for i, p in enumerate(self.ids)}
        # photo_owner is sorted, so each actor's photos are one contiguous block
        # A block starts wherever the owner changes; np.r_[True, ...] marks the first photo. Every actor
        # keeps at least one photo (gallery.build_template), so there is exactly one start per row.
        self._starts = np.flatnonzero(np.r_[True, np.diff(self.photo_owner) != 0])

    def __len__(self):
        """Number of actors in the gallery (G)."""
        return len(self.ids)

    def scores(self, emb: np.ndarray, mode: str = "mean") -> np.ndarray:
        """Similarity of one face to every actor.

        Args:
            emb: (512,) float32 L2-normalized face embedding.
            mode: 'mean' template, 'max' over the actor's photos, or 'both' (average of the two). Any
                value other than 'mean' or 'max' is treated as 'both'.

        Returns:
            (G,) float32 cosine similarity per gallery row.
        """
        # all vectors are unit length, so the dot product is the cosine similarity
        s_mean = self.templates @ emb
        if mode == "mean":
            return s_mean
        # score every photo, then take the max within each actor's contiguous block of photos:
        # np.maximum.reduceat reduces each slice [starts[i], starts[i+1]) in one vectorized call
        s_max = np.maximum.reduceat(self.photo_emb @ emb, self._starts)
        return s_max if mode == "max" else 0.5 * (s_mean + s_max)

    def top_k(self, scores: np.ndarray, k: int = 5, restrict: np.ndarray | None = None) -> list[Match]:
        """The k highest-scoring actors.

        Args:
            scores: (G,) similarity per gallery row, from scores().
            k: number of matches to return.
            restrict: optional array of gallery rows to search within (e.g. one show's cast, from
                rows_for()).

        Returns:
            Up to k Match objects, highest score first (prob is None). Empty if restrict is empty.
        """
        rows = np.arange(len(scores)) if restrict is None else restrict
        if len(rows) == 0:
            return []
        sub = scores[rows]
        # argsort positions index into sub; map them back to gallery rows
        order = rows[np.argsort(-sub)[:k]]
        return [self.match_for(int(r), scores) for r in order]

    def match_for(self, row: int, scores: np.ndarray, prob: float | None = None) -> Match:
        """Build the Match for one gallery row.

        Args:
            row: gallery row of the actor.
            scores: (G,) similarity per gallery row; scores[row] becomes Match.score.
            prob: optional posterior probability to store in Match.prob.

        Returns:
            The Match, with name and profile photo looked up in people.json.
        """
        pid = int(self.ids[row])
        p = self.people.get(str(pid), {})
        return Match(pid, p.get("name", str(pid)), float(scores[row]), p.get("profile_path"), prob)

    def rows_for(self, person_ids) -> np.ndarray:
        """Gallery rows of the given actors, e.g. to restrict top_k() to one show's cast.

        Args:
            person_ids: iterable of TMDb person ids. Ids that are not in the gallery are skipped.

        Returns:
            Sorted (n,) int64 array of gallery rows.
        """
        return np.array(sorted(self.row[i] for i in person_ids if i in self.row), dtype=np.int64)


def identify(img_bgr, engine, gallery: Gallery, k: int = 5, threshold: float = DEFAULT_THRESHOLD,
             restrict: np.ndarray | None = None, mode: str = "mean", min_size: float = 0) -> list[FaceResult]:
    """Detect every face in an image and match it against the gallery.

    Args:
        img_bgr: (H, W, 3) uint8 BGR image (faces.read_image).
        engine: a faces.FaceEngine (anything with a .faces(img_bgr) method returning faces.Face objects).
        gallery: the loaded Gallery.
        k: number of candidate actors kept per face.
        threshold: a face whose best cosine score is below this is marked unknown.
        restrict: optional gallery rows to search within (Gallery.rows_for). The unknown flag is then
            judged on the best restricted match, but FaceResult.scores still covers every actor.
        mode: similarity mode passed to Gallery.scores ('mean', 'max' or 'both').
        min_size: faces whose shorter side is below this many pixels are skipped.

    Returns:
        One FaceResult per kept face, in the engine's order (largest face first).
    """
    results = []
    for f in engine.faces(img_bgr):
        if f.size < min_size:
            continue
        # full score vector over the gallery, then the top k (optionally within `restrict`)
        scores = gallery.scores(f.embedding, mode)
        matches = gallery.top_k(scores, k, restrict)
        results.append(FaceResult(
            bbox=[round(float(v), 1) for v in f.bbox], det_score=round(f.det_score, 3),
            size=round(f.size, 1), matches=matches,
            unknown=not matches or matches[0].score < threshold, scores=scores,
        ))
    return results
