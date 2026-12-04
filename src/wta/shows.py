"""Show inference from the faces and the scene (proposal steps 4 and 5), and re-ranking each face by it.

Model. A screenshot comes from one title t (TV show or movie). Each visible face is someone
from t's cast, weighted by screen time (TV: episode count; movies: equal), except that with
probability RHO it is someone the credits don't explain (an extra, an uncredited role). Matching
gives face i a distribution p_i(a) over gallery actors (softmax of cosine scores) plus
p_out_i, "not in the gallery". Compared with "no title in particular" (t0, every actor equally
likely), face i's likelihood ratio for t is

    LR_i(t) = p_out_i + RHO * (1 - p_out_i) + (1 - RHO) * |G| * sum_a p_i(a) * w(a, t) / W(t)

where W(t) sums w over t's cast in the gallery. Dividing by W(t) is what stops long-running
procedurals (Law & Order: SVU has 366 gallery actors) from winning just because everyone
guested once. One face alone rarely pins down a title (each actor has dozens), but two or three
faces that share one title do.

The scene classifier (step 3) sees the whole frame with the faces greyed out, so given t it is
independent of the faces. It outputs calibrated P(s | frame) over the shows it was trained on,
with training frequencies q_s. For a trained show s the frame is p_s / q_s times likelier than for
a random trained show; mixed with 1 at weight SCENE_ALPHA so that a confident wrong guess (a show
it never saw, a movie, a screenshot unlike TMDb stills) can't veto the faces:

    LR_scene(s) = (1 - SCENE_ALPHA) + SCENE_ALPHA * p_s / q_s,     LR_scene(t) = 1 for other titles

sum_s q_s LR_scene(s) = 1, so on average the scene moves mass between trained shows but not
between trained shows and everything else. Then

    P(t | faces, scene) ∝ prior(t) * LR_scene(t) * prod_i LR_i(t),     P(t0 | ...) ∝ P_OTHER

with prior(t) ∝ (1 + TMDb popularity)^PRIOR_POWER. The trained shows are added to the title list
even when no gallery actor is credited in them, so the scene alone can still name them.

Each face's actors are then re-scored by averaging over titles given everything except that face
(the other faces and the scene; using the face's own evidence would count it twice):
P(a_i | all) ∝ p_i(a) * sum_t P(t | others) * P(a | t) / (1 / |G|). With no other faces and no
scene there is nothing to re-rank by, so single faces are left alone unless the scene is used.

TEMPERATURE comes from the gallery's own photos (same-actor scores ~0.77 vs ~0.01 for different
actors) softened for screenshots; SCENE_ALPHA is tuned on held-out frames (`wta show-eval`).
The rest are first guesses to tune on the labeled screenshot test set.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np

from .match import FaceResult, Gallery

TEMPERATURE = 0.02  # softmax temperature on cosine scores
OUT_SCORE = 0.30  # cosine at which an actor is as likely as "someone not in the gallery"
RHO = 0.10  # chance a face isn't explained by the title's credits
# prior mass of "none of the titles in the gallery's credits". Not tunable on TMDb stills: every one
# of them is from a title in the index, so the log-likelihood keeps improving down to 0 (see README)
P_OTHER = 0.1
PRIOR_POWER = 1.0  # title prior ∝ (1 + popularity) ** PRIOR_POWER (tuned: `wta show-eval --tune-prior`)
N_CANDIDATES = 30  # actors per face that take part in title scoring
MIN_FACES = 2  # without the scene, re-rank only when at least this many faces were found
SCENE_ALPHA = 0.9  # weight of the scene classifier's likelihood ratio (tuned: `wta show-eval`)


@dataclass
class TitleGuess:
    key: str  # "tv:136315" / "movie:634649"
    media_type: str
    id: int
    title: str
    year: int | None
    prob: float
    # face index -> (person_id, name) of that face's most likely cast member of this title
    support: dict[int, tuple[int, str]] = field(default_factory=dict)


@dataclass
class ShowInference:
    titles: list[TitleGuess]  # most probable first
    p_other: float  # "none of these titles"
    n_faces: int
    reranked: bool
    scene: bool = False  # scene classifier evidence was used


def _logsumexp(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + float(np.log(np.sum(np.exp(x - m))))


class ShowIndex:
    """Which titles each gallery actor is credited in, with screen-time weights w(a, t) / W(t).

    extra_titles: titles to include even if no gallery actor is credited in them (the scene
    classifier's shows), as dicts with key ("tv:1399"), title, year, popularity.
    """

    def __init__(self, gallery: Gallery, prior_power: float = PRIOR_POWER, this_year: int | None = None,
                 extra_titles: list[dict] | None = None):
        self.gallery = gallery
        # no release date or a future one = not out yet, so it can't be in a screenshot. These
        # small announced casts otherwise look like strong evidence when two of their actors appear.
        this_year = this_year or date.today().year
        keys: dict[str, int] = {}
        meta: list[dict] = []
        per_actor: list[dict[int, float]] = []
        for pid in gallery.ids:
            mine: dict[int, float] = {}
            for c in gallery.people.get(str(int(pid)), {}).get("credits", []):
                media = c.get("media_type")
                if c.get("self") or media not in ("tv", "movie") or c.get("id") is None:
                    continue
                if c.get("year") is None or c["year"] > this_year:
                    continue
                key = f"{media}:{c['id']}"
                t = keys.get(key)
                if t is None:
                    t = keys[key] = len(meta)
                    meta.append({"key": key, "media_type": media, "id": int(c["id"]),
                                 "title": c.get("title") or key, "year": c.get("year"), "popularity": 0.0})
                meta[t]["popularity"] = max(meta[t]["popularity"], c.get("popularity") or 0.0)
                w = float(max(c.get("episodes") or 1, 1)) if media == "tv" else 1.0
                mine[t] = max(mine.get(t, 0.0), w)  # several characters in one title: count once
            per_actor.append(mine)
        for x in extra_titles or ():
            t = keys.get(x["key"])
            if t is None:
                media, tid = x["key"].split(":")
                keys[x["key"]] = len(meta)
                meta.append({"key": x["key"], "media_type": media, "id": int(tid), "title": x.get("title") or x["key"],
                             "year": x.get("year"), "popularity": float(x.get("popularity") or 0.0)})
            else:
                meta[t]["popularity"] = max(meta[t]["popularity"], x.get("popularity") or 0.0)

        self.meta = meta
        self.keys = keys
        W = np.zeros(len(meta))
        for mine in per_actor:
            for t, w in mine.items():
                W[t] += w
        self.cast_size = np.zeros(len(meta), np.int32)
        self.actor_titles: list[np.ndarray] = []
        self.actor_weights: list[np.ndarray] = []
        for mine in per_actor:
            t = np.fromiter(mine.keys(), np.int64, len(mine))
            w = np.fromiter(mine.values(), np.float64, len(mine))
            self.actor_titles.append(t)
            self.actor_weights.append(w / W[t] if len(t) else w)
            self.cast_size[t] += 1
        pop = np.array([m["popularity"] for m in meta])
        lp = prior_power * np.log1p(pop)
        self.log_prior = lp - _logsumexp(lp)

    def __len__(self):
        return len(self.meta)

    def title_index(self, keys) -> np.ndarray:
        """Positions of title keys in self.meta (-1 if absent)."""
        return np.array([self.keys.get(k, -1) for k in keys], np.int64)

    def cast_rows(self, key: str) -> np.ndarray:
        """Gallery rows credited in a title (e.g. to restrict matching to it)."""
        t = self.keys.get(key)
        if t is None:
            return np.array([], np.int64)
        return np.array([r for r, ts in enumerate(self.actor_titles) if t in ts], np.int64)


def _face_dist(scores: np.ndarray, temperature: float, out_score: float):
    """Softmax over gallery actors + 'not in gallery'. Returns (p over actors, p_out)."""
    logits = np.append(scores / temperature, out_score / temperature)
    p = np.exp(logits - _logsumexp(logits))
    return p[:-1], float(p[-1])


def face_evidence(results: list[FaceResult], index: ShowIndex, *, temperature: float = TEMPERATURE,
                  out_score: float = OUT_SCORE, rho: float = RHO, n_candidates: int = N_CANDIDATES):
    """Per face: (p over actors, p_out, candidate rows, log LR_i over index titles)."""
    G = len(index.gallery)
    terms = []
    for r in results:
        if r.scores is None:
            raise ValueError("FaceResult has no score vector; use match.identify")
        p, p_out = _face_dist(r.scores, temperature, out_score)
        n = min(n_candidates, G)
        cand = np.argpartition(-p, n - 1)[:n]
        mass = np.zeros(len(index))
        for a in cand:
            np.add.at(mass, index.actor_titles[a], p[a] * index.actor_weights[a])
        base = p_out + rho * (1 - p_out)
        terms.append((p, p_out, cand, np.log(base + (1 - rho) * G * mass)))
    return terms


def scene_evidence(index: ShowIndex, probs: np.ndarray, keys: list[str], class_prior: np.ndarray | None = None,
                   alpha: float = SCENE_ALPHA) -> np.ndarray:
    """log LR_scene over index titles (see the module docstring).

    probs: the classifier's calibrated P(show | frame) over its shows `keys`; class_prior: how often
    each show appeared in its training data (uniform if None)."""
    probs = np.asarray(probs, np.float64)
    q = np.full(len(keys), 1 / len(keys)) if class_prior is None else np.asarray(class_prior, np.float64)
    out = np.zeros(len(index))
    t = index.title_index(keys)
    ok = t >= 0
    out[t[ok]] = np.log((1 - alpha) + alpha * probs[ok] / q[ok])
    return out


def _posterior(log_post: np.ndarray, log_t0: float) -> tuple[np.ndarray, float]:
    z = np.logaddexp(_logsumexp(log_post), log_t0)
    return np.exp(log_post - z), float(np.exp(log_t0 - z))


def infer_shows(results: list[FaceResult], index: ShowIndex, *, k: int | None = None,
                temperature: float = TEMPERATURE, out_score: float = OUT_SCORE, rho: float = RHO,
                p_other: float = P_OTHER, n_candidates: int = N_CANDIDATES, min_faces: int = MIN_FACES,
                log_prior: np.ndarray | None = None, scene: np.ndarray | None = None,
                top_titles: int = 5) -> ShowInference:
    """Infer the title from all faces' match scores (and the scene, if given) and re-rank each
    face's matches in place (Match.prob is set; .score stays the raw cosine). Faces are re-ranked
    when there are >= min_faces of them, or any with scene evidence.

    results must come from match.identify (they carry each face's full score vector).
    log_prior: optional per-title log prior aligned with index.meta (default: popularity).
    scene: per-title log LR from scene_evidence().
    """
    G = len(index.gallery)
    log_prior = index.log_prior if log_prior is None else log_prior
    terms = face_evidence(results, index, temperature=temperature, out_score=out_score, rho=rho,
                          n_candidates=n_candidates)
    log_post = np.log1p(-p_other) + log_prior
    if scene is not None:
        log_post = log_post + scene
    for *_, llr in terms:
        log_post = log_post + llr
    log_t0 = float(np.log(p_other))
    post, p0 = _posterior(log_post, log_t0)

    top = np.argsort(-post)[:top_titles]
    titles = []
    for t in top:
        m = index.meta[t]
        g = TitleGuess(m["key"], m["media_type"], m["id"], m["title"], m["year"], float(post[t]))
        for i, (p, _, cand, _) in enumerate(terms):
            best, best_p = None, 0.05  # only name a supporting actor with some real probability
            for a in cand:
                if p[a] > best_p and t in index.actor_titles[a]:
                    best, best_p = a, p[a]
            if best is not None:
                pid = int(index.gallery.ids[best])
                g.support[i] = (pid, index.gallery.people.get(str(pid), {}).get("name", str(pid)))
        titles.append(g)

    rerank = len(results) >= min_faces or (scene is not None and len(results) > 0)
    if rerank:
        for r, (p, p_out, cand, llr) in zip(results, terms):
            post_i, p0_i = _posterior(log_post - llr, log_t0)  # titles given everything but this face
            # E_t[P(a|t)] relative to uniform 1/G; t0 and titles a isn't in contribute 1 and rho
            base = p0_i + rho * (1 - p0_i)
            factor = np.array([base + (1 - rho) * G * float(post_i[index.actor_titles[a]] @ index.actor_weights[a])
                               for a in cand])
            w = p[cand] * factor
            rest = (1 - p_out - p[cand].sum()) * base  # actors outside the candidates
            total = w.sum() + max(rest, 0.0) + p_out
            order = np.argsort(-w)[: (k or len(r.matches) or 5)]
            r.matches = [index.gallery.match_for(int(cand[j]), r.scores, prob=float(w[j] / total))
                         for j in order]
            r.p_out = float(p_out / total)
            r.unknown = not r.matches or r.matches[0].prob < r.p_out
    return ShowInference(titles, p0, len(results), rerank, scene is not None)
