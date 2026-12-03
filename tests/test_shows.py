import json

import numpy as np

from wta.match import FaceResult, Gallery
from wta.shows import ShowIndex, infer_shows, scene_evidence

N = 60  # gallery size; ids 1..N, rows 0..N-1


def _credit(media, tid, title, episodes=None, popularity=10.0, self_=False):
    return {"media_type": media, "id": tid, "title": title, "character": "", "year": 2020,
            "episodes": episodes, "popularity": popularity, "poster_path": None, "self": self_}


def _gallery(tmp_path, credits: dict[int, list[dict]]) -> Gallery:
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
    s = np.full(len(g), 0.02, np.float32)
    for pid, v in scores_by_id.items():
        s[g.row[pid]] = v
    return FaceResult([0, 0, 1, 1], 0.9, 100, g.top_k(s, k), False, scores=s)


def _base_credits():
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
    # actors 1 and 2 share both Show One (main cast) and the 43-actor Procedural (1 episode each)
    g = _gallery(tmp_path, _base_credits())
    inf = infer_shows([_face(g, {1: 0.7}), _face(g, {2: 0.7})], ShowIndex(g))
    probs = {t.key: t.prob for t in inf.titles}
    assert probs["tv:1"] > 10 * probs.get("tv:9", 0.0)


def test_self_credits_are_ignored(tmp_path):
    # actors 1 and 3 only share a talk show (self credits): no title should be confident
    g = _gallery(tmp_path, _base_credits())
    idx = ShowIndex(g)
    assert "tv:7" not in idx.keys
    faces = [_face(g, {1: 0.7}), _face(g, {3: 0.7})]
    inf = infer_shows(faces, idx)
    assert all(t.prob < 0.5 for t in inf.titles)
    assert faces[0].matches[0].person_id == 1 and faces[1].matches[0].person_id == 3


def test_unreleased_titles_are_ignored(tmp_path):
    c = _base_credits()
    for i in (1, 2):
        c[i].append(_credit("tv", 11, "Untitled Project") | {"year": None})
        c[i].append(_credit("movie", 12, "Next Year's Movie") | {"year": 2099})
    idx = ShowIndex(_gallery(tmp_path, c))
    assert "tv:11" not in idx.keys and "movie:12" not in idx.keys and "tv:1" in idx.keys


def test_single_face_is_not_reranked(tmp_path):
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
    g = _gallery(tmp_path, _base_credits())
    idx = ShowIndex(g, extra_titles=EXTRA)
    face = _face(g, {3: 0.34, 2: 0.32})  # actor 3 (Movie Five) slightly ahead of actor 2 (Show One)
    inf = infer_shows([face], idx, scene=scene_evidence(idx, _scene({"tv:1": 0.9}), SCENE_KEYS))
    assert inf.reranked and inf.scene
    assert inf.titles[0].key == "tv:1"
    assert face.matches[0].person_id == 2


def test_uninformative_scene_changes_nothing(tmp_path):
    # the classifier outputting its own training frequencies is no evidence: LR = 1 everywhere
    g = _gallery(tmp_path, _base_credits())
    idx = ShowIndex(g, extra_titles=EXTRA)
    q = np.random.default_rng(1).dirichlet(np.ones(len(SCENE_KEYS)))
    a = infer_shows([_face(g, {1: 0.7}), _face(g, {2: 0.7})], idx)
    b = infer_shows([_face(g, {1: 0.7}), _face(g, {2: 0.7})], idx, scene=scene_evidence(idx, q, SCENE_KEYS, q))
    assert [t.key for t in a.titles] == [t.key for t in b.titles]
    assert np.allclose([t.prob for t in a.titles], [t.prob for t in b.titles])


def test_scene_alone_names_a_show_without_gallery_cast(tmp_path):
    g = _gallery(tmp_path, _base_credits())
    idx = ShowIndex(g, extra_titles=EXTRA)
    assert idx.cast_size[idx.keys["tv:99"]] == 0 and "tv:1000" not in idx.keys
    inf = infer_shows([], idx, scene=scene_evidence(idx, _scene({"tv:99": 0.99}), SCENE_KEYS, alpha=0.9))
    assert inf.titles[0].key == "tv:99" and inf.titles[0].prob > 0.5
    assert not inf.reranked


def test_confident_scene_cannot_veto_two_faces(tmp_path):
    g = _gallery(tmp_path, _base_credits())
    idx = ShowIndex(g, extra_titles=EXTRA)
    inf = infer_shows([_face(g, {1: 0.7}), _face(g, {2: 0.7})], idx,
                      scene=scene_evidence(idx, _scene({"tv:99": 0.99}), SCENE_KEYS, alpha=0.5))
    assert inf.titles[0].key == "tv:1" and inf.titles[0].prob > 0.5


def test_weak_faces_carry_little_evidence(tmp_path):
    # two faces far below the out score are mostly "not in gallery": the posterior stays at the prior
    g = _gallery(tmp_path, _base_credits())
    idx = ShowIndex(g)
    faces = [_face(g, {1: 0.12}), _face(g, {2: 0.12})]
    inf = infer_shows(faces, idx, p_other=0.5)
    assert abs(inf.p_other - 0.5) < 0.02
    prior = {m["key"]: 0.5 * np.exp(lp) for m, lp in zip(idx.meta, idx.log_prior)}
    assert all(abs(t.prob - prior[t.key]) < 0.02 for t in inf.titles)
    assert all(f.unknown for f in faces)
