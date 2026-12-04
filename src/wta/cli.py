"""Command line entry point: `uv run wta <command>`."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)
# Windows consoles/redirects default to cp1252; some libraries (torch.onnx) print emoji
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")


def cmd_gallery(a):
    from . import gallery as g
    from .tmdb import TMDb

    tmdb = TMDb()
    ids = g.select(tmdb, a.popular, a.tv, a.movies)
    print(f"selected {len(ids)} actors")
    people = g.fetch(tmdb, ids, max_photos=a.photos)
    g.download_photos(tmdb, people, ids)
    if a.no_embed:
        return
    g.embed(people, ids)
    stats = g.assemble(people)
    print(json.dumps(stats, indent=2))


def cmd_assemble(a):
    from . import gallery as g

    print(json.dumps(g.assemble(json.loads(g.PEOPLE.read_text())), indent=2))


def _show_rows(gallery, show: str):
    from .tmdb import TMDb

    tmdb = TMDb()
    hits = tmdb.search_tv(show)
    media = "tv"
    if not hits:
        hits, media = tmdb.search_movie(show), "movie"
    if not hits:
        sys.exit(f"no show or movie found for {show!r}")
    t = hits[0]
    cast = tmdb.tv_cast(t["id"]) if media == "tv" else tmdb.movie_cast(t["id"])
    ids = {c["id"] for c in cast}
    rows = gallery.rows_for(ids)
    title = t.get("name") or t.get("title")
    print(f"restricting to {title} ({media}): {len(rows)}/{len(ids)} cast members are in the gallery")
    return rows


def cmd_identify(a):
    import cv2

    from . import config
    from .faces import FaceEngine, read_image
    from .match import Gallery, identify

    gallery = Gallery()
    engine = FaceEngine(det_size=a.det_size)
    restrict = _show_rows(gallery, a.show) if a.show else None
    shows = restrict is None and not a.no_shows
    clf = None
    if shows and not a.no_scene:
        from .scene.infer import MODEL_DIR, SceneClassifier

        if (MODEL_DIR / "model.onnx").exists():
            clf = SceneClassifier()
        else:
            print(f"(no scene classifier at {MODEL_DIR}: faces only)")
    img = read_image(a.image)
    results = identify(img, engine, gallery, k=a.k, threshold=a.threshold, restrict=restrict, mode=a.mode)
    print(f"{len(results)} face(s) in {a.image}  (gallery: {len(gallery)} actors)")

    inf = None
    if shows and (results or clf):
        from .shows import ShowIndex, infer_shows, scene_evidence

        index = ShowIndex(gallery, extra_titles=clf.titles() if clf else None)
        scene = None
        if clf:
            probs = clf.probs(img, [r.bbox for r in results])
            scene = scene_evidence(index, probs, clf.keys, clf.class_prior)
            print("scene classifier: " + ", ".join(f"{s.name} {s.prob:.0%}" for s in clf.top_k(probs, 3)))
        inf = infer_shows(results, index, k=a.k, scene=scene)
        note = "" if inf.reranked or not results else "  (one face, no scene: matches not re-ranked)"
        print(f"\nlikely title{note}:")
        for t in inf.titles[:3]:
            year = f" ({t.year})" if t.year else ""
            who = ", ".join(f"face {i}={name}" for i, (_, name) in sorted(t.support.items()))
            print(f"   {t.prob:6.1%}  {t.title}{year}  [{t.media_type} {t.id}]  {who}")
        print(f"   {inf.p_other:6.1%}  (none of these / can't tell)")

    for i, r in enumerate(results):
        tag = "UNKNOWN? " if r.unknown else ""
        out = f"  P(not in gallery)={r.p_out:.2f}" if r.p_out is not None else ""
        print(f"\nface {i}  size={r.size:.0f}px det={r.det_score:.2f}  {tag}{out}")
        for m in r.matches:
            prob = f"  P={m.prob:.2f}" if m.prob is not None else ""
            print(f"   {m.score:.3f}{prob}  {m.name}  (tmdb {m.person_id})")

    out = Path(a.out) if a.out else config.OUTPUTS / (Path(a.image).stem + "_annotated.jpg")
    out.parent.mkdir(parents=True, exist_ok=True)
    vis = img.copy()
    for i, r in enumerate(results):
        x1, y1, x2, y2 = map(int, r.bbox)
        color = (0, 0, 255) if r.unknown else (0, 200, 0)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = f"{i}: " + ("?" if r.unknown else f"{r.matches[0].name} {r.matches[0].score:.2f}")
        cv2.putText(vis, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.imwrite(str(out), vis)
    print(f"\nannotated image: {out}")


def cmd_label(a):
    import uvicorn

    from .labeler.server import DEFAULT_DIR, create_app

    root = Path(a.dir) if a.dir else DEFAULT_DIR
    print(f"labels: {root / 'labels.json'}\nopen http://{a.host}:{a.port}")
    uvicorn.run(create_app(root), host=a.host, port=a.port, log_level="warning")


def cmd_scene_data(a):
    from .scene.data import build

    print(json.dumps(build(n_train=a.shows, n_unseen=a.unseen, max_episodes=a.episodes,
                           max_backdrops=a.backdrops), indent=2))


def cmd_scene_train(a):
    from .scene.train import train

    from .scene.train import MODEL_DIR

    m = train(arch=a.arch, epochs=a.epochs, batch=a.batch, lr=a.lr, mask=not a.no_mask, drop_path=a.drop_path,
              mix=a.mix, min_scale=a.min_scale, workers=a.workers, out_dir=Path(a.out) if a.out else MODEL_DIR)
    print(json.dumps({k: m[k] for k in ("arch", "mask_faces", "temperature", "val", "test", "unseen")}, indent=2))


def cmd_scene_export(a):
    from .scene.train import MODEL_DIR, export_dir

    export_dir(Path(a.dir) if a.dir else MODEL_DIR)


def cmd_scene(a):
    from .faces import FaceEngine, read_image
    from .scene.infer import SceneClassifier

    img = read_image(a.image)
    clf = SceneClassifier()
    boxes = [f.bbox.tolist() for f in FaceEngine().faces(img)] if clf.mask else None
    for s in clf.top_k(clf.probs(img, boxes), a.k):
        year = f" ({s.year})" if s.year else ""
        print(f"{s.prob:6.1%}  {s.name}{year}  [{s.key}]")


def cmd_show_eval(a):
    from .show_eval import PRIOR_RESULTS, RESULTS, evaluate, tune_prior

    if a.tune_prior:
        out = tune_prior()
        print(f"chosen on val + unseen_tune: PRIOR_POWER={out['prior_power']} P_OTHER={out['p_other']} "
              f"(SCENE_ALPHA={out['alpha']})")
        for name in ("current", "chosen"):
            for g, s in out[name].items():
                ca = f"{s['confident_acc']:.1%}" if s["confident_acc"] is not None else "-"
                print(f"  {name:7s} {g:12s} top-1 {s['top1']:6.1%}  ≥50% confident {s['confident']:6.1%} (right {ca})"
                      f"  log-lik {s['loglik']:.2f}")
        print(f"\nfull results: {PRIOR_RESULTS}")
        return
    out = evaluate(refresh=a.refresh)
    print(f"SCENE_ALPHA chosen on val + unseen_tune: {out['alpha']}   (classifier alone, test top-1: "
          f"{out['classifier_argmax_top1_test']:.1%})")
    for g, res in out["results"].items():
        print(f"\n{g}: {out['frames'][g]} frames, title answerable in {out['frames_with_answerable_title'][g]:.0%}")
        for name, s in res.items():
            ca = f"{s['confident_acc']:.1%}" if s["confident_acc"] is not None else "-"
            print(f"  {name:6s} top-1 {s['top1']:6.1%}  top-3 {s['top3']:6.1%}  ≥50% confident {s['confident']:6.1%}"
                  f" (right {ca})  log-lik {s['loglik']:.2f}")
    print(f"\nfull results: {RESULTS}")


def cmd_eval(a):
    from .evaluate import RESULTS, evaluate

    out = evaluate(parts=a.parts, refresh=a.refresh)
    print(json.dumps({k: out[k] for k in a.parts if k in out}, indent=1))
    print(f"\nfull results: {RESULTS}  (failure sheets next to it)")


def cmd_serve(a):
    import uvicorn

    from .app.server import create_app

    print(f"open http://{a.host}:{a.port}")
    uvicorn.run(create_app(), host=a.host, port=a.port, log_level="warning")


def cmd_bundle(a):
    from .app.bundle import bundle

    bundle(Path(a.out))


def main(argv=None):
    p = argparse.ArgumentParser(prog="wta", description="Who's That Actor?")
    sub = p.add_subparsers(required=True)

    g = sub.add_parser("gallery", help="build/extend the actor gallery from TMDb (resumable)")
    g.add_argument("--popular", type=int, default=2000, help="most popular actors to include")
    g.add_argument("--tv", type=int, default=0, help="also add main casts of the N most-voted TV shows")
    g.add_argument("--movies", type=int, default=0, help="also add main casts of the N most-voted movies")
    g.add_argument("--photos", type=int, default=5, help="max profile photos per actor")
    g.add_argument("--no-embed", action="store_true", help="only download (embed later / elsewhere)")
    g.set_defaults(fn=cmd_gallery)

    s = sub.add_parser("assemble", help="rebuild templates from already-embedded faces")
    s.set_defaults(fn=cmd_assemble)

    i = sub.add_parser("identify", help="identify the actors in a screenshot")
    i.add_argument("image")
    i.add_argument("--show", help="restrict the search to this show/movie's cast")
    i.add_argument("-k", type=int, default=5)
    i.add_argument("--threshold", type=float, default=0.30)
    i.add_argument("--mode", choices=["mean", "max", "both"], default="mean")
    i.add_argument("--no-shows", action="store_true",
                   help="faces only: skip show inference and cast re-ranking")
    i.add_argument("--no-scene", action="store_true",
                   help="infer the show from the faces only (skip the scene classifier)")
    i.add_argument("--det-size", type=int, default=640)
    i.add_argument("--out", help="where to save the annotated image")
    i.set_defaults(fn=cmd_identify)

    lb = sub.add_parser("label", help="run the test-set labeling tool (local web page)")
    lb.add_argument("--dir", help="test-set folder (default: testset/)")
    lb.add_argument("--host", default="127.0.0.1")
    lb.add_argument("--port", type=int, default=8770)
    lb.set_defaults(fn=cmd_label)

    sd = sub.add_parser("scene-data", help="download the scene-classifier dataset from TMDb (resumable)")
    sd.add_argument("--shows", type=int, default=200, help="shows the classifier learns")
    sd.add_argument("--unseen", type=int, default=30, help="next-ranked shows held out entirely")
    sd.add_argument("--episodes", type=int, default=60, help="max episodes sampled per show")
    sd.add_argument("--backdrops", type=int, default=80, help="max text-free backdrops per show")
    sd.set_defaults(fn=cmd_scene_data)

    st = sub.add_parser("scene-train", help="train + evaluate the scene classifier, export ONNX (train extra)")
    st.add_argument("--arch", default="convnext_tiny",
                    choices=["convnext_tiny", "resnet50", "efficientnet_v2_s", "regnet_y_16gf"])
    st.add_argument("--epochs", type=int, default=15)
    st.add_argument("--batch", type=int, default=48)
    st.add_argument("--lr", type=float, default=1e-4)
    st.add_argument("--no-mask", action="store_true", help="don't grey out faces (ablation)")
    st.add_argument("--drop-path", type=float, default=0.0, help="stochastic depth (ConvNeXt/EfficientNet)")
    st.add_argument("--mix", type=float, default=0.0, help="probability of CutMix/MixUp per batch")
    st.add_argument("--min-scale", type=float, default=0.45, help="smallest random crop (fraction of frame)")
    st.add_argument("--out", help="output folder (default data/scene/model)")
    st.add_argument("--workers", type=int, default=6)
    st.set_defaults(fn=cmd_scene_train)

    se = sub.add_parser("scene-export", help="re-export model.onnx from a run's best.pt (train extra)")
    se.add_argument("--dir", help="run folder (default data/scene/model)")
    se.set_defaults(fn=cmd_scene_export)

    sc = sub.add_parser("scene", help="guess the show from the whole frame (scene classifier)")
    sc.add_argument("image")
    sc.add_argument("-k", type=int, default=5)
    sc.set_defaults(fn=cmd_scene)

    ev = sub.add_parser("show-eval", help="evaluate show inference (faces / scene / both) on held-out frames")
    ev.add_argument("--refresh", action="store_true", help="recompute faces + classifier output (cached)")
    ev.add_argument("--tune-prior", action="store_true",
                    help="grid over PRIOR_POWER and P_OTHER at the current SCENE_ALPHA instead")
    ev.set_defaults(fn=cmd_show_eval)

    fe = sub.add_parser("eval", help="evaluate the face matcher: held-out photos, TMDb stills, labeled test set")
    fe.add_argument("parts", nargs="*", default=["photos", "frames", "testset"],
                    choices=["photos", "frames", "testset"])
    fe.add_argument("--refresh", action="store_true", help="recompute cached faces")
    fe.set_defaults(fn=cmd_eval)

    sv = sub.add_parser("serve", help="run the web app")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8780)
    sv.set_defaults(fn=cmd_serve)

    bd = sub.add_parser("bundle", help="copy the app + the data it needs into a folder for Hugging Face Spaces")
    bd.add_argument("--out", default="build/space")
    bd.set_defaults(fn=cmd_bundle)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
