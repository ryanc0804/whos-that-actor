"""Tests for show inference and re-ranking (shows.py) on a small synthetic gallery.

The gallery has N random actors whose credits are written by hand, and faces are FaceResults with
made-up cosine score vectors, so each test controls exactly which actors a face could be and which
titles they share.
"""

import json

import numpy as np

from wta.match import FaceResult, Gallery
from wta.shows import ShowIndex, hinted_prior, infer_shows, scene_evidence

N = 60  # gallery size; ids 1..N, rows 0..N-1


def _credit(media, tid, title, episodes=None, popularity=10.0, self_=False):
    """One credit in the format of tmdb.slim_credit (released in 2020).

    Args:
        media: "tv" or "movie".
        tid: TMDb title id.
        title: title name.
        episodes: episode count (TV), None for movies.
        popularity: TMDb popularity of the title (drives the title prior).
        self_: mark it as a self/host appearance, which ShowIndex ignores.

    Returns:
        The credit dict.
    """
    return {"media_type": media, "id": tid, "title": title, "character": "", "year": 2020,
            "episodes": episodes, "popularity": popularity, "poster_path": None, "self": self_}


def _gallery(tmp_path, credits: dict[int, list[dict]]) -> Gallery:
    """Write and load a gallery of N actors (ids 1..N) with random templates and the given credits.

    Args:
        tmp_path: pytest temporary folder for gallery.npz / people.json.
        credits: person id -> list of credits (_credit); actors not listed have none.

    Returns:
        The loaded match.Gallery (each actor has one photo, equal to their template).
    """
    rng = np.random.default_rng(0)
    ids = np.arange(1, N + 1)
    tpls = rng.normal(size=(N, 512)).astype(np.float32)
    tpls /= np.linalg.norm(tpls, axis=1, keepdims=True)
    np.savez(tmp_path / "g.npz", person_ids=ids, templates=tpls, photo_emb=tpls,
             photo_owner=np.arange(N, dtype=np.int32))
    people = {str(i): {"name": f"actor{i}", "credits": credits.get(int(i), [])} for i in ids}
    (tmp_path / "p.json").write_text(json.dumps(people))
    return Gallery(tmp_path / "g.npz", tmp_path / "p.json")


def _face(g: Gallery, scores_by_id: dict[int, float], k=5) -> FaceResult:
    """A face with a hand-set score vector, as match.identify would return it.

    Args:
        g: the gallery.
        scores_by_id: person id -> cosine score; every other actor gets 0.02 (a typical score for a
            different person).
        k: number of matches kept.

    Returns:
        FaceResult with the full score vector and its top-k matches by score.
    """
    s = np.full(len(g), 0.02, np.float32)
    for pid, v in scores_by_id.items():
        s[g.row[pid]] = v
    return FaceResult([0, 0, 1, 1], 0.9, 100, g.top_k(s, k), False, scores=s)


def _base_credits():
    """Credits shared by most tests (see the comment below); returns person id -> list of credits."""
    # show 1: actors 1, 2 as main cast. Procedural 9: actors 1, 2, 4 and 40 others, one episode each.
    # Movie 5: actors 3, 4.
    c = {i: [] for i in range(1, N + 1)}
    for i in (1, 2):
        c[i].append(_credit("tv", 1, "Show One", episodes=40))
    for i in [1, 2, 4] + list(range(10, 50)):
        c[i].append(_credit("tv", 9, "Procedural", episodes=1, popularity=50))
    for i in (3, 4):
        c[i].append(_credit("movie", 5, "Movie Five"))
    c[1].append(_credit("tv", 7, "Talk Show", episodes=3, self_=True))
    c[3].append(_credit("tv", 7, "Talk Show", episodes=3, self_=True))
    return c


def test_shared_show_wins_and_reranks_ambiguous_face(tmp_path):
    """Two faces whose actors share a show name it, and the ambiguous face is re-ranked to that cast."""
    g = _gallery(tmp_path, _base_credits())
    idx = ShowIndex(g)
    # face 0 is clearly actor 1; face 1 is between actor 2 (true, in Show One) and actor 3 (no shared title)
    faces = [_face(g, {1: 0.70}), _face(g, {3: 0.34, 2: 0.32})]
    assert faces[1].matches[0].person_id == 3
    inf = infer_shows(faces, idx)
    assert inf.reranked
    assert inf.titles[0].key == "tv:1" and inf.titles[0].prob > 0.5
    assert inf.titles[0].support == {0: (1, "actor1"), 1: (2, "actor2")}
    assert faces[1].matches[0].person_id == 2  # re-ranked by the shared show
    assert faces[1].matches[0].score == np.float32(0.32)  # raw cosine kept
    assert faces[0].matches[0].person_id == 1 and faces[0].matches[0].prob > 0.9


def test_big_procedural_does_not_beat_a_small_shared_show(tmp_path):
    """Dividing by W(t) keeps a large procedural cast from outscoring a small show both actors lead."""
    # actors 1 and 2 share both Show One (main cast) and the 43-actor Procedural (1 episode each)
    g = _gallery(tmp_path, _base_credits())
    inf = infer_shows([_face(g, {1: 0.7}), _face(g, {2: 0.7})], ShowIndex(g))
    probs = {t.key: t.prob for t in inf.titles}
    assert probs["tv:1"] > 10 * probs.get("tv:9", 0.0)


def test_self_credits_are_ignored(tmp_path):
    """Self credits (talk-show appearances) are not indexed, so they do not link two actors."""
    # actors 1 and 3 only share a talk show (self credits): no title should be confident
    g = _gallery(tmp_path, _base_credits())
    idx = ShowIndex(g)
    assert "tv:7" not in idx.keys
    faces = [_face(g, {1: 0.7}), _face(g, {3: 0.7})]
    inf = infer_shows(faces, idx)
    assert all(t.prob < 0.5 for t in inf.titles)
    assert faces[0].matches[0].person_id == 1 and faces[1].matches[0].person_id == 3


def test_unreleased_titles_are_ignored(tmp_path):
    """Titles with no year or a future year are left out of the index."""
    c = _base_credits()
    for i in (1, 2):
        # dict | dict overrides the year of the default credit
        c[i].append(_credit("tv", 11, "Untitled Project") | {"year": None})
        c[i].append(_credit("movie", 12, "Next Year's Movie") | {"year": 2099})
    idx = ShowIndex(_gallery(tmp_path, c))
    assert "tv:11" not in idx.keys and "movie:12" not in idx.keys and "tv:1" in idx.keys


def test_single_face_is_not_reranked(tmp_path):
    """Without the scene, a lone face keeps its cosine ranking and gets no probability."""
    g = _gallery(tmp_path, _base_credits())
    face = _face(g, {3: 0.34, 2: 0.32})
    inf = infer_shows([face], ShowIndex(g))
    assert not inf.reranked
    assert face.matches[0].person_id == 3 and face.matches[0].prob is None


# a 100-show classifier: Show One, a show with no gallery cast (only extra_titles puts it in the
# index), and 98 shows nobody in the gallery is credited in (not in the index at all)
SCENE_KEYS = ["tv:1", "tv:99"] + [f"tv:{1000 + i}" for i in range(98)]
EXTRA = [{"key": "tv:99", "title": "No Gallery Cast", "year": 2020, "popularity": 5.0}]


def _scene(top: dict[str, float]) -> np.ndarray:
    """Classifier output: the given probabilities, the rest spread over the other shows."""
    p = np.full(len(SCENE_KEYS), (1 - sum(top.values())) / (len(SCENE_KEYS) - len(top)))
    for k, v in top.items():
        p[SCENE_KEYS.index(k)] = v
    return p


def test_scene_reranks_a_single_face(tmp_path):
    """With scene evidence for Show One, a single ambiguous face is re-ranked to Show One's actor."""
    g = _gallery(tmp_path, _base_credits())
    idx = ShowIndex(g, extra_titles=EXTRA)
    face = _face(g, {3: 0.34, 2: 0.32})  # actor 3 (Movie Five) slightly ahead of actor 2 (Show One)
    inf = infer_shows([face], idx, scene=scene_evidence(idx, _scene({"tv:1": 0.9}), SCENE_KEYS))
    assert inf.reranked and inf.scene
    assert inf.titles[0].key == "tv:1"
    assert face.matches[0].person_id == 2


def test_uninformative_scene_changes_nothing(tmp_path):
    """A scene output equal to the class prior (p_s = q_s) leaves the title posterior unchanged."""
    # the classifier outputting its own training frequencies is no evidence: LR = 1 everywhere
    g = _gallery(tmp_path, _base_credits())
    idx = ShowIndex(g, extra_titles=EXTRA)
    q = np.random.default_rng(1).dirichlet(np.ones(len(SCENE_KEYS)))
    a = infer_shows([_face(g, {1: 0.7}), _face(g, {2: 0.7})], idx)
    b = infer_shows([_face(g, {1: 0.7}), _face(g, {2: 0.7})], idx, scene=scene_evidence(idx, q, SCENE_KEYS, q))
    assert [t.key for t in a.titles] == [t.key for t in b.titles]
    assert np.allclose([t.prob for t in a.titles], [t.prob for t in b.titles])


def test_scene_alone_names_a_show_without_gallery_cast(tmp_path):
    """With no faces, a confident scene names a show that no gallery actor is credited in."""
    g = _gallery(tmp_path, _base_credits())
    idx = ShowIndex(g, extra_titles=EXTRA)
    assert idx.cast_size[idx.keys["tv:99"]] == 0 and "tv:1000" not in idx.keys
    inf = infer_shows([], idx, scene=scene_evidence(idx, _scene({"tv:99": 0.99}), SCENE_KEYS, alpha=0.9))
    assert inf.titles[0].key == "tv:99" and inf.titles[0].prob > 0.5
    assert not inf.reranked


def test_confident_scene_cannot_veto_two_faces(tmp_path):
    """Two faces that share a show outweigh a confident scene vote for a different show."""
    g = _gallery(tmp_path, _base_credits())
    idx = ShowIndex(g, extra_titles=EXTRA)
    inf = infer_shows([_face(g, {1: 0.7}), _face(g, {2: 0.7})], idx,
                      scene=scene_evidence(idx, _scene({"tv:99": 0.99}), SCENE_KEYS, alpha=0.5))
    assert inf.titles[0].key == "tv:1" and inf.titles[0].prob > 0.5


def test_named_title_decides_an_ambiguous_face(tmp_path):
    """A title the user names wins and re-ranks even a single face toward its cast."""
    g = _gallery(tmp_path, _base_credits())
    idx = ShowIndex(g)
    log_prior, p_other = hinted_prior(idx, "tv:1")
    assert np.isclose(np.exp(log_prior).sum(), 1.0) and p_other < 0.01
    face = _face(g, {3: 0.34, 2: 0.32})  # actor 3 (Movie Five) slightly ahead of actor 2 (Show One)
    inf = infer_shows([face], idx, log_prior=log_prior, p_other=p_other, min_faces=1)
    assert inf.reranked
    assert inf.titles[0].key == "tv:1" and inf.titles[0].prob > 0.9
    assert face.matches[0].person_id == 2


def test_named_title_cannot_override_clear_faces(tmp_path):
    """Two faces that clearly share a show outweigh a different title named by the user."""
    g = _gallery(tmp_path, _base_credits())
    idx = ShowIndex(g)
    log_prior, p_other = hinted_prior(idx, "movie:5")  # neither actor 1 nor 2 is in Movie Five
    faces = [_face(g, {1: 0.7}), _face(g, {2: 0.7})]
    inf = infer_shows(faces, idx, log_prior=log_prior, p_other=p_other, min_faces=1)
    assert inf.titles[0].key == "tv:1" and inf.titles[0].prob > 0.5
    assert faces[0].matches[0].person_id == 1 and faces[1].matches[0].person_id == 2


def test_weak_faces_carry_little_evidence(tmp_path):
    """Faces that are probably not in the gallery leave the posterior at the prior and are unknown."""
    # two faces far below the out score are mostly "not in gallery": the posterior stays at the prior
    g = _gallery(tmp_path, _base_credits())
    idx = ShowIndex(g)
    faces = [_face(g, {1: 0.12}), _face(g, {2: 0.12})]
    inf = infer_shows(faces, idx, p_other=0.5)
    assert abs(inf.p_other - 0.5) < 0.02
    # expected posterior = prior: (1 - p_other) * normalized popularity prior
    prior = {m["key"]: 0.5 * np.exp(lp) for m, lp in zip(idx.meta, idx.log_prior)}
    assert all(abs(t.prob - prior[t.key]) < 0.02 for t in inf.titles)
    assert all(f.unknown for f in faces)
