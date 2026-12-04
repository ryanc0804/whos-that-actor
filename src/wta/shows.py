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
even when no gallery actor is credited in them, so the scene alone can still name them. When the
user names the title (the app's show box), it gets HINT_WEIGHT of the prior instead (hinted_prior).

Each face's actors are then re-scored by averaging over titles given everything except that face
(the other faces and the scene; using the face's own evidence would count it twice):
P(a_i | all) ∝ p_i(a) * sum_t P(t | others) * P(a | t) / (1 / |G|). With no other faces and no
scene there is nothing to re-rank by, so single faces are left alone unless the scene is used.

TEMPERATURE comes from the gallery's own photos (same-actor scores ~0.77 vs ~0.01 for different
actors) softened for screenshots; SCENE_ALPHA is tuned on held-out frames (`wta show-eval`).
The rest are first guesses to tune on the labeled screenshot test set.

In the code: ShowIndex holds the titles, w(a, t) / W(t) and the prior; face_evidence computes
log LR_i(t) for every face; scene_evidence computes log LR_scene(t); infer_shows adds them up in log
space, normalizes against t0 with logsumexp, and re-ranks each face's matches. Working with sums of
logs instead of products of LRs keeps the arithmetic stable however many faces are multiplied in.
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
# share of the prior given to a title the user names (the app's show box); the usual prior keeps the
# rest, so faces that clearly belong to another title can still outweigh the name
HINT_WEIGHT = 0.99


@dataclass
class TitleGuess:
    """One candidate title in the posterior returned by infer_shows.

    Attributes:
        key: "<media_type>:<TMDb id>", e.g. "tv:1399".
        media_type: "tv" or "movie".
        id: TMDb id of the show or movie.
        title: display name.
        year: year of first release or first air date, or None if unknown.
        prob: posterior probability P(t | faces, scene).
        support: face index (position in the results list) -> (person_id, name) of the most likely
            actor for that face among those credited in this title. Faces with no candidate credited
            here at probability above 0.05 are left out.
    """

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
    """Result of infer_shows.

    Attributes:
        titles: the most probable titles (top_titles of them), most probable first.
        p_other: posterior probability of t0, "none of these titles / can't tell".
        n_faces: number of faces used.
        reranked: whether each face's matches were re-ranked (Match.prob and FaceResult.p_out set).
        scene: whether scene classifier evidence was used.
    """

    titles: list[TitleGuess]  # most probable first
    p_other: float  # "none of these titles"
    n_faces: int
    reranked: bool
    scene: bool = False  # scene classifier evidence was used


def _logsumexp(x: np.ndarray) -> float:
    """Compute log(sum(exp(x))) without overflow.

    Args:
        x: 1-D array of log values (must not be empty).

    Returns:
        log(sum(exp(x))) as a float.
    """
    # subtract the max first: the largest term becomes exp(0) = 1, so nothing overflows and at least
    # one term does not underflow
    m = float(np.max(x))
    return m + float(np.log(np.sum(np.exp(x - m))))


class ShowIndex:
    """Which titles each gallery actor is credited in, with screen-time weights w(a, t) / W(t).

    extra_titles: titles to include even if no gallery actor is credited in them (the scene
    classifier's shows), as dicts with key ("tv:1399"), title, year, popularity.

    Titles are numbered 0..T-1 in the order they are first seen; every per-title array below uses that
    numbering. w(a, t) is the actor's episode count for TV (at least 1) and 1 for a movie; W(t) is the
    sum of w over t's gallery cast, so w(a, t) / W(t) is the chance that a face from t that the credits
    explain is actor a (screen-time model, module docstring).

    Attributes:
        gallery: the match.Gallery the index was built from.
        meta: per title, a dict with key, media_type, id, title, year and popularity (the highest
            TMDb popularity seen for it).
        keys: title key ("tv:1399") -> title number.
        cast_size: (T,) int32 number of gallery actors credited in each title.
        actor_titles: per gallery row, (n_a,) int64 numbers of the titles the actor is credited in.
        actor_weights: per gallery row, (n_a,) float64 w(a, t) / W(t) for those titles.
        log_prior: (T,) float64 log prior over titles: log of (1 + popularity)^prior_power, normalized
            so the probabilities sum to 1.
    """

    def __init__(self, gallery: Gallery, prior_power: float = PRIOR_POWER, this_year: int | None = None,
                 extra_titles: list[dict] | None = None):
        """Build the title index from the credits in the gallery's people.json.

        Args:
            gallery: the loaded gallery; its people records supply each actor's credits.
            prior_power: exponent of the popularity prior (PRIOR_POWER).
            this_year: credits with a year after this one, or with no year, are skipped as not yet
                released (default: the current year). extra_titles are not filtered.
            extra_titles: see the class docstring (scene.infer.SceneClassifier.titles()).
        """
        self.gallery = gallery
        # no release date or a future one = not out yet, so it can't be in a screenshot. These
        # small announced casts otherwise look like strong evidence when two of their actors appear.
        this_year = this_year or date.today().year
        keys: dict[str, int] = {}
        meta: list[dict] = []
        per_actor: list[dict[int, float]] = []  # per gallery row: title number -> w(a, t)
        # Pass 1: collect each actor's titles and weights, numbering titles as they are first seen
        for pid in gallery.ids:
            mine: dict[int, float] = {}
            for c in gallery.people.get(str(int(pid)), {}).get("credits", []):
                media = c.get("media_type")
                # skip appearances as themselves / voice roles (tmdb.is_self_credit) and malformed credits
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
                # screen-time weight: episodes for TV (a missing count counts as 1), 1 for a movie
                w = float(max(c.get("episodes") or 1, 1)) if media == "tv" else 1.0
                mine[t] = max(mine.get(t, 0.0), w)  # several characters in one title: count once
            per_actor.append(mine)
        # Add the scene classifier's shows, even with no gallery cast, so the scene alone can name them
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
        # Pass 2: W(t) = total weight of each title's gallery cast
        W = np.zeros(len(meta))
        for mine in per_actor:
            for t, w in mine.items():
                W[t] += w
        self.cast_size = np.zeros(len(meta), np.int32)
        self.actor_titles: list[np.ndarray] = []
        self.actor_weights: list[np.ndarray] = []
        # Pass 3: per actor, arrays of title numbers and normalized weights w(a, t) / W(t)
        for mine in per_actor:
            t = np.fromiter(mine.keys(), np.int64, len(mine))
            w = np.fromiter(mine.values(), np.float64, len(mine))
            self.actor_titles.append(t)
            self.actor_weights.append(w / W[t] if len(t) else w)
            self.cast_size[t] += 1  # t has no repeats (dict keys), so fancy-index += counts each once
        # Popularity prior: log((1 + pop)^power), normalized in log space
        pop = np.array([m["popularity"] for m in meta])
        lp = prior_power * np.log1p(pop)
        self.log_prior = lp - _logsumexp(lp)

    def __len__(self):
        """Number of titles in the index (T)."""
        return len(self.meta)

    def title_index(self, keys) -> np.ndarray:
        """Positions of title keys in self.meta (-1 if absent).

        Args:
            keys: iterable of title keys such as "tv:1399".

        Returns:
            (len(keys),) int64 title numbers, -1 for keys not in the index.
        """
        return np.array([self.keys.get(k, -1) for k in keys], np.int64)

    def cast_rows(self, key: str) -> np.ndarray:
        """Gallery rows credited in a title (e.g. to restrict matching to it).

        Args:
            key: title key such as "tv:1399".

        Returns:
            (n,) int64 gallery rows, ascending; empty if the title is not in the index.
        """
        t = self.keys.get(key)
        if t is None:
            return np.array([], np.int64)
        return np.array([r for r, ts in enumerate(self.actor_titles) if t in ts], np.int64)


def _face_dist(scores: np.ndarray, temperature: float, out_score: float):
    """Softmax over gallery actors + 'not in gallery'. Returns (p over actors, p_out).

    "Not in gallery" is one extra class with a fixed score out_score, so an actor whose cosine equals
    out_score is exactly as likely as "someone else", and p_out is large when no actor scores well.

    Args:
        scores: (G,) cosine similarity of the face to every gallery actor.
        temperature: softmax temperature; smaller makes the distribution sharper.
        out_score: score of the "not in gallery" class.

    Returns:
        (p, p_out): p is (G,) float64 P(face is actor a); p_out is P(not in gallery). They sum to 1.
    """
    logits = np.append(scores / temperature, out_score / temperature)
    p = np.exp(logits - _logsumexp(logits))
    return p[:-1], float(p[-1])


def face_evidence(results: list[FaceResult], index: ShowIndex, *, temperature: float = TEMPERATURE,
                  out_score: float = OUT_SCORE, rho: float = RHO, n_candidates: int = N_CANDIDATES):
    """Per face: (p over actors, p_out, candidate rows, log LR_i over index titles).

    Implements LR_i(t) from the module docstring. Only the n_candidates most likely actors of each face
    contribute to the sum over actors; the rest have negligible probability, and skipping them means only
    n_candidates credit lists are visited per face instead of |G|.

    Args:
        results: faces from match.identify (each must carry its full score vector).
        index: the title index.
        temperature, out_score: softmax settings (_face_dist).
        rho: probability that a face is not explained by the title's credits (RHO).
        n_candidates: actors per face that take part in title scoring.

    Returns:
        One tuple per face, in order: (p, p_out, cand, llr) with p (G,) float64 over actors, p_out a
        float, cand (n,) int gallery rows of the candidates (not sorted), and llr (T,) float64 log LR_i(t)
        for every title in the index.

    Raises:
        ValueError: if a FaceResult has no score vector.
    """
    G = len(index.gallery)
    terms = []
    for r in results:
        if r.scores is None:
            raise ValueError("FaceResult has no score vector; use match.identify")
        p, p_out = _face_dist(r.scores, temperature, out_score)
        n = min(n_candidates, G)
        # the n most likely actors, in O(G) (argpartition only separates them from the rest, no sort)
        cand = np.argpartition(-p, n - 1)[:n]
        # mass[t] = sum over candidates a of p(a) * w(a, t) / W(t): the face's match probability that
        # falls on t's cast, weighted by screen time
        mass = np.zeros(len(index))
        for a in cand:
            # scatter-add p(a) * w(a, t) / W(t) into each title t that actor a is credited in
            np.add.at(mass, index.actor_titles[a], p[a] * index.actor_weights[a])
        # LR_i(t) = p_out + rho (1 - p_out) + (1 - rho) |G| mass[t]. The first two terms do not depend on t:
        # a face not in the gallery is equally likely under every title, and the rho share of faces the
        # credits don't explain is spread uniformly over the gallery, as under t0. Multiplying by |G|
        # divides by t0's uniform P(a) = 1 / |G|.
        base = p_out + rho * (1 - p_out)
        terms.append((p, p_out, cand, np.log(base + (1 - rho) * G * mass)))
    return terms


def scene_evidence(index: ShowIndex, probs: np.ndarray, keys: list[str], class_prior: np.ndarray | None = None,
                   alpha: float = SCENE_ALPHA) -> np.ndarray:
    """log LR_scene over index titles (see the module docstring).

    probs: the classifier's calibrated P(show | frame) over its shows `keys`; class_prior: how often
    each show appeared in its training data (uniform if None).

    Args:
        index: the title index; the classifier's shows should be in it (ShowIndex extra_titles).
        probs: (S,) classifier probabilities, aligned with keys.
        keys: the classifier's S show keys ("tv:1399", ...).
        class_prior: (S,) training frequency q_s of each show, summing to 1; uniform if None.
        alpha: weight of the classifier's likelihood ratio (SCENE_ALPHA); 0 ignores the scene.

    Returns:
        (T,) float64 log LR_scene(t) for every title in the index: 0 for titles the classifier does not
        know, log((1 - alpha) + alpha * p_s / q_s) for its shows. Shows missing from the index are
        skipped.
    """
    probs = np.asarray(probs, np.float64)
    q = np.full(len(keys), 1 / len(keys)) if class_prior is None else np.asarray(class_prior, np.float64)
    out = np.zeros(len(index))  # log 1 = 0: no evidence for titles the classifier was not trained on
    t = index.title_index(keys)
    ok = t >= 0  # classifier shows that are in the index
    out[t[ok]] = np.log((1 - alpha) + alpha * probs[ok] / q[ok])
    return out


def hinted_prior(index: ShowIndex, key: str, weight: float = HINT_WEIGHT,
                 p_other: float = P_OTHER) -> tuple[np.ndarray, float]:
    """The title prior when the user names the title the screenshot is from.

    The named title gets `weight` of the prior mass and the usual prior (index.log_prior over titles,
    p_other for t0) shares the rest. That makes the name a strong hint rather than a rule: it decides
    the title when the faces are ambiguous or fit several titles, but two or three faces that clearly
    share a different title still outweigh it. Pass the result to infer_shows as log_prior and p_other.

    Args:
        index: the title index.
        key: the named title, e.g. "tv:1402"; must be in the index.
        weight: share of the prior given to the named title (HINT_WEIGHT).
        p_other: the usual prior probability of t0 (P_OTHER).

    Returns:
        (log_prior, p_other): (T,) log prior over titles, normalized to sum to 1 as infer_shows expects,
        and the new prior probability of t0.

    Raises:
        KeyError: if key is not in the index.
    """
    t = index.keys[key]
    # the usual prior scaled to the share the name leaves over, plus the named title's share
    prior = (1 - weight) * (1 - p_other) * np.exp(index.log_prior)
    prior[t] += weight
    p_other = (1 - weight) * p_other
    # prior sums to 1 - p_other; infer_shows scales the titles' log prior by 1 - p_other itself
    return np.log(prior / (1 - p_other)), p_other


def _posterior(log_post: np.ndarray, log_t0: float) -> tuple[np.ndarray, float]:
    """Normalize unnormalized log scores of the titles and of t0 into probabilities.

    Args:
        log_post: (T,) unnormalized log posterior of each title.
        log_t0: unnormalized log posterior of t0 ("none of these titles").

    Returns:
        (post, p0): (T,) float64 title probabilities and the probability of t0; together they sum to 1.
    """
    # log of the normalizer over titles and t0, computed in log space to avoid overflow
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

    Args:
        results: the image's faces (FaceResult with .scores). Modified in place when re-ranked:
            matches, p_out and unknown are replaced.
        index: the title index.
        k: matches to keep per re-ranked face (default: as many as the face had, or 5 if none). The
            re-ranked matches are drawn from the face's n_candidates candidates.
        temperature, out_score, rho, n_candidates: face model settings (see face_evidence).
        p_other: prior probability of t0, "none of the titles in the index".
        min_faces: without the scene, re-rank only when at least this many faces were found.
        log_prior: (T,) log prior over titles (default index.log_prior).
        scene: (T,) log LR_scene from scene_evidence(), or None to use the faces only.
        top_titles: number of titles to return.

    Returns:
        A ShowInference with the top_titles most probable titles and P(t0).
    """
    G = len(index.gallery)
    log_prior = index.log_prior if log_prior is None else log_prior
    terms = face_evidence(results, index, temperature=temperature, out_score=out_score, rho=rho,
                          n_candidates=n_candidates)
    # Title posterior: log prior + log LR_scene + sum_i log LR_i. The titles share 1 - p_other of the
    # prior mass (log_prior sums to 1 over titles), t0 gets p_other. All LRs are relative to t0, so
    # t0's score is just its prior.
    log_post = np.log1p(-p_other) + log_prior
    if scene is not None:
        log_post = log_post + scene
    for *_, llr in terms:
        log_post = log_post + llr
    log_t0 = float(np.log(p_other))
    post, p0 = _posterior(log_post, log_t0)

    # Report the top titles, each with the face -> actor assignments that support it
    top = np.argsort(-post)[:top_titles]
    titles = []
    for t in top:
        m = index.meta[t]
        g = TitleGuess(m["key"], m["media_type"], m["id"], m["title"], m["year"], float(post[t]))
        for i, (p, _, cand, _) in enumerate(terms):
            # the face's most likely candidate that is credited in title t
            best, best_p = None, 0.05  # only name a supporting actor with some real probability
            for a in cand:
                if p[a] > best_p and t in index.actor_titles[a]:
                    best, best_p = a, p[a]
            if best is not None:
                pid = int(index.gallery.ids[best])
                g.support[i] = (pid, index.gallery.people.get(str(pid), {}).get("name", str(pid)))
        titles.append(g)

    # Re-rank each face by P(a_i | all) ∝ p_i(a) * E_t[P(a | t)] / (1 / |G|), where t follows the
    # posterior given everything except this face (otherwise its own evidence would count twice)
    rerank = len(results) >= min_faces or (scene is not None and len(results) > 0)
    if rerank:
        for r, (p, p_out, cand, llr) in zip(results, terms):
            post_i, p0_i = _posterior(log_post - llr, log_t0)  # titles given everything but this face
            # E_t[P(a|t)] relative to uniform 1/G; t0 and titles a isn't in contribute 1 and rho
            # With P(a | t) = (1 - rho) w(a, t) / W(t) + rho / |G| and P(a | t0) = 1 / |G|, this is
            # p0_i + rho (1 - p0_i) + (1 - rho) |G| sum_t post_i(t) w(a, t) / W(t)
            base = p0_i + rho * (1 - p0_i)
            factor = np.array([base + (1 - rho) * G * float(post_i[index.actor_titles[a]] @ index.actor_weights[a])
                               for a in cand])
            w = p[cand] * factor  # unnormalized posterior of each candidate actor
            # Normalizer: candidates + non-candidate actors (their remaining probability mass, with only
            # the title-independent factor `base`: their credits are ignored) + "not in gallery", whose
            # likelihood does not depend on the title, so its factor is 1. max(rest, 0) guards against
            # rounding below 0.
            rest = (1 - p_out - p[cand].sum()) * base  # actors outside the candidates
            total = w.sum() + max(rest, 0.0) + p_out
            order = np.argsort(-w)[: (k or len(r.matches) or 5)]
            # rebuild the match list in posterior order; Match.score keeps the raw cosine
            r.matches = [index.gallery.match_for(int(cand[j]), r.scores, prob=float(w[j] / total))
                         for j in order]
            r.p_out = float(p_out / total)
            # after re-ranking, "unknown" means the best actor is less likely than "not in gallery"
            r.unknown = not r.matches or r.matches[0].prob < r.p_out
    return ShowInference(titles, p0, len(results), rerank, scene is not None)
