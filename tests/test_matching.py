import json

import numpy as np

from wta.gallery import _normalize, build_template


def _ident(rng, d=512):
    return _normalize(rng.normal(size=d))


def _noisy(rng, base, noise):
    return _normalize(base + noise * _normalize(rng.normal(size=base.shape)))


def test_template_picks_actor_and_drops_mislabeled_photo():
    rng = np.random.default_rng(0)
    actor, costar, stranger = _ident(rng), _ident(rng), _ident(rng)
    # photos 0-2: actor alone; photo 3: actor + co-star; photo 4: mislabeled (someone else)
    photo_idx = np.array([0, 1, 2, 3, 3, 4])
    emb = np.stack([_noisy(rng, actor, 0.8), _noisy(rng, actor, 0.8), _noisy(rng, actor, 0.8),
                    _noisy(rng, costar, 0.8), _noisy(rng, actor, 0.8), _noisy(rng, stranger, 0.8)])
    det = np.full(6, 0.9, np.float32)
    size = np.array([200, 200, 200, 300, 150, 200], np.float32)  # co-star is the bigger face
    tpl, kept = build_template(photo_idx, emb, det, size)
    assert len(kept) == 4  # stranger photo dropped
    assert tpl @ actor > 0.75
    assert abs(tpl @ costar) < 0.2


def test_outlier_is_judged_against_the_other_photos():
    # Real faces of different people aren't orthogonal (~0.1 similarity). With only 3 photos,
    # a mean that includes the stranger's own photo puts them at ~0.5 and they'd be kept.
    rng = np.random.default_rng(2)
    actor, orth = _ident(rng), _ident(rng)
    stranger = _normalize(0.1 * actor + np.sqrt(0.99) * _normalize(orth - (orth @ actor) * actor))
    emb = np.stack([_noisy(rng, actor, 0.6), _noisy(rng, actor, 0.6), stranger])
    ok = dict(det=np.full(3, 0.9, np.float32), size=np.full(3, 200, np.float32))
    _, kept = build_template(np.arange(3), emb, **ok)
    assert len(kept) == 2
    # two photos that disagree: no majority, keep both
    _, kept = build_template(np.arange(2), emb[1:], det=ok["det"][:2], size=ok["size"][:2])
    assert len(kept) == 2


def test_gallery_search_and_restrict(tmp_path):
    from wta.match import Gallery

    rng = np.random.default_rng(1)
    ids = np.array([10, 20, 30])
    tpls = np.stack([_ident(rng) for _ in ids]).astype(np.float32)
    photo_emb = np.repeat(tpls, 2, axis=0)
    owner = np.repeat(np.arange(3), 2).astype(np.int32)
    np.savez(tmp_path / "g.npz", person_ids=ids, templates=tpls, photo_emb=photo_emb, photo_owner=owner)
    (tmp_path / "p.json").write_text(json.dumps({str(i): {"name": f"actor{i}"} for i in ids}))
    g = Gallery(tmp_path / "g.npz", tmp_path / "p.json")

    q = _noisy(rng, tpls[1], 0.5)
    for mode in ("mean", "max", "both"):
        top = g.top_k(g.scores(q, mode), k=2)
        assert top[0].person_id == 20 and top[0].name == "actor20"
    # restricting to a cast that excludes actor 20 must not return them
    rows = g.rows_for({10, 30, 999})
    assert [m.person_id for m in g.top_k(g.scores(q), 5, rows)] != [] and 20 not in \
        [m.person_id for m in g.top_k(g.scores(q), 5, rows)]
