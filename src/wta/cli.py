"""Command line entry point: `uv run wta <command>`.

Each subcommand is a thin wrapper that parses its options (see main()) and calls into the library
modules, which are imported lazily inside the command so that `wta --help` and the light commands
start fast and do not need the heavy optional dependencies (InsightFace, ONNX Runtime, torch).

    gallery / assemble                  build the actor gallery from TMDb (gallery.py)
    identify                            actors (and likely show) in one screenshot, from the terminal
    label                               the test-set labeling tool (labeler/)
    scene-data / scene-train / scene-export / scene
                                        the scene-to-show classifier (scene/)
    show-eval / eval                    evaluation of show inference and of the face matcher
    serve / bundle                      the web app and its Hugging Face Spaces bundle (app/)
"""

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
    """`wta gallery`: build or extend the actor gallery from TMDb.

    Runs the gallery stages in order (see gallery.py): select the actors, fetch their details and
    credits, download their profile photos, embed every face, and assemble one template per actor.
    Every stage skips work that is already on disk, so the command can be re-run to resume or extend.

    Args:
        a: Parsed arguments: popular (number of most popular TMDb actors), tv / movies (also add the
            main casts of the N most-voted TV shows / movies), photos (max profile photos per actor)
            and no_embed (stop after downloading, e.g. to embed on another machine).
    """
    from . import gallery as g
    from .tmdb import TMDb

    tmdb = TMDb()
    # 1. which person ids are in the gallery (data/gallery/selected.json)
    ids = g.select(tmdb, a.popular, a.tv, a.movies)
    print(f"selected {len(ids)} actors")
    # 2-3. names, photo lists and credits (people.json), then the photos themselves
    people = g.fetch(tmdb, ids, max_photos=a.photos)
    g.download_photos(tmdb, people, ids)
    if a.no_embed:
        return
    # 4-5. face embeddings per photo, then one cleaned template per actor (gallery.npz)
    g.embed(people, ids)
    stats = g.assemble(people)
    print(json.dumps(stats, indent=2))


def cmd_assemble(a):
    """`wta assemble`: rebuild gallery.npz from the face embeddings already on disk.

    Useful after changing the template rules in gallery.build_template: nothing is downloaded or
    re-embedded. Prints the assembly statistics (actors kept, photos kept/dropped).

    Args:
        a: Parsed arguments (this command has no options).
    """
    from . import gallery as g

    print(json.dumps(g.assemble(json.loads(g.PEOPLE.read_text())), indent=2))


def _show_rows(gallery, show: str):
    """Gallery rows of one show's or movie's cast, for `wta identify --show`.

    Searches TMDb for a TV show with that name first and falls back to movies; the first search hit
    is used. Prints how many of its cast members are in the gallery.

    Args:
        gallery: The loaded match.Gallery.
        show: Title to search for, as typed by the user.

    Returns:
        Sorted int64 array of gallery rows (match.Gallery.rows_for) for the cast members that are in
        the gallery; passed to match.identify as `restrict`.

    Exits the program with a message if TMDb finds neither a show nor a movie by that name.
    """
    from .tmdb import TMDb

    tmdb = TMDb()
    hits = tmdb.search_tv(show)
    media = "tv"
    if not hits:
        hits, media = tmdb.search_movie(show), "movie"
    if not hits:
        sys.exit(f"no show or movie found for {show!r}")
    t = hits[0]
    # TV: everyone who appeared in any season (aggregate credits); movie: the film's cast
    cast = tmdb.tv_cast(t["id"]) if media == "tv" else tmdb.movie_cast(t["id"])
    ids = {c["id"] for c in cast}
    rows = gallery.rows_for(ids)
    title = t.get("name") or t.get("title")
    print(f"restricting to {title} ({media}): {len(rows)}/{len(ids)} cast members are in the gallery")
    return rows


def cmd_identify(a):
    """`wta identify`: name the actors in one screenshot and guess which title it is from.

    Detects and matches every face against the gallery, then (unless turned off) infers the likely
    title from all faces together plus the scene classifier and re-ranks each face's matches by it
    (shows.infer_shows). Prints the likely titles and each face's matches, and saves a copy of the
    image with the face boxes drawn in (green: matched, red: probably not in the gallery).

    Args:
        a: Parsed arguments: image (path of the screenshot), show (optional title: search only that
            cast, which also turns show inference off), k (matches per face), threshold (cosine below
            which the best match is flagged as unknown), mode (gallery scoring: "mean" template, "max"
            over the actor's photos, or "both"), no_shows (faces only), no_scene (show inference from
            the faces only), det_size (detector input size) and out (path of the annotated image).
    """
    import cv2

    from . import config
    from .faces import FaceEngine, read_image
    from .match import Gallery, identify

    # load the gallery and the detector; --show restricts matching to one cast
    gallery = Gallery()
    engine = FaceEngine(det_size=a.det_size)
    restrict = _show_rows(gallery, a.show) if a.show else None
    # show inference makes no sense when the title is already given (--show) or was turned off
    shows = restrict is None and not a.no_shows
    clf = None
    if shows and not a.no_scene:
        from .scene.infer import MODEL_DIR, SceneClassifier

        # the scene classifier is optional: without a trained model the show comes from faces alone
        if (MODEL_DIR / "model.onnx").exists():
            clf = SceneClassifier()
        else:
            print(f"(no scene classifier at {MODEL_DIR}: faces only)")
    # detect every face and score it against the gallery (top-k raw cosine matches per face)
    img = read_image(a.image)
    results = identify(img, engine, gallery, k=a.k, threshold=a.threshold, restrict=restrict, mode=a.mode)
    print(f"{len(results)} face(s) in {a.image}  (gallery: {len(gallery)} actors)")

    # show inference: needs at least one face or the scene classifier to have anything to go on
    inf = None
    if shows and (results or clf):
        from .shows import ShowIndex, infer_shows, scene_evidence

        # the classifier's shows are added to the title index even if no gallery actor is credited in them
        index = ShowIndex(gallery, extra_titles=clf.titles() if clf else None)
        scene = None
        if clf:
            # the face boxes are greyed out before classification, as in training
            probs = clf.probs(img, [r.bbox for r in results])
            scene = scene_evidence(index, probs, clf.keys, clf.class_prior)
            print("scene classifier: " + ", ".join(f"{s.name} {s.prob:.0%}" for s in clf.top_k(probs, 3)))
        # combine faces + scene into P(title); this also re-ranks each face's matches in place
        inf = infer_shows(results, index, k=a.k, scene=scene)
        note = "" if inf.reranked or not results else "  (one face, no scene: matches not re-ranked)"
        print(f"\nlikely title{note}:")
        for t in inf.titles[:3]:
            year = f" ({t.year})" if t.year else ""
            # which face supports this title, and as which cast member
            who = ", ".join(f"face {i}={name}" for i, (_, name) in sorted(t.support.items()))
            print(f"   {t.prob:6.1%}  {t.title}{year}  [{t.media_type} {t.id}]  {who}")
        print(f"   {inf.p_other:6.1%}  (none of these / can't tell)")

    # per-face report: cosine score always; P (posterior) and P(not in gallery) only after re-ranking
    for i, r in enumerate(results):
        tag = "UNKNOWN? " if r.unknown else ""
        out = f"  P(not in gallery)={r.p_out:.2f}" if r.p_out is not None else ""
        print(f"\nface {i}  size={r.size:.0f}px det={r.det_score:.2f}  {tag}{out}")
        for m in r.matches:
            prob = f"  P={m.prob:.2f}" if m.prob is not None else ""
            print(f"   {m.score:.3f}{prob}  {m.name}  (tmdb {m.person_id})")

    # annotated copy of the image: one box + label per face (default: data/outputs/<name>_annotated.jpg)
    out = Path(a.out) if a.out else config.OUTPUTS / (Path(a.image).stem + "_annotated.jpg")
    out.parent.mkdir(parents=True, exist_ok=True)
    vis = img.copy()
    for i, r in enumerate(results):
        x1, y1, x2, y2 = map(int, r.bbox)
        # BGR: red for "probably not in the gallery", green for a match
        color = (0, 0, 255) if r.unknown else (0, 200, 0)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = f"{i}: " + ("?" if r.unknown else f"{r.matches[0].name} {r.matches[0].score:.2f}")
        # label above the box, kept inside the image at the top edge
        cv2.putText(vis, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.imwrite(str(out), vis)
    print(f"\nannotated image: {out}")


def cmd_label(a):
    """`wta label`: run the test-set labeling tool (labeler/server.py) as a local web page.

    Args:
        a: Parsed arguments: dir (test-set folder, default testset/), host and port to serve on.
    """
    import uvicorn

    from .labeler.server import DEFAULT_DIR, create_app

    root = Path(a.dir) if a.dir else DEFAULT_DIR
    print(f"labels: {root / 'labels.json'}\nopen http://{a.host}:{a.port}")
    uvicorn.run(create_app(root), host=a.host, port=a.port, log_level="warning")


def cmd_scene_data(a):
    """`wta scene-data`: download the scene-classifier dataset from TMDb (scene/data.py).

    Prints the dataset statistics (images per split, near-duplicates dropped, images per class).

    Args:
        a: Parsed arguments: shows (number of shows the classifier learns), unseen (next-ranked shows
            held out entirely), episodes (max episodes sampled per show) and backdrops (max
            text-free backdrops per show).
    """
    from .scene.data import build

    print(json.dumps(build(n_train=a.shows, n_unseen=a.unseen, max_episodes=a.episodes,
                           max_backdrops=a.backdrops), indent=2))


def cmd_scene_train(a):
    """`wta scene-train`: train, evaluate and export the scene classifier (scene/train.py).

    Needs the `train` extra (torch). Prints the main metrics: architecture, whether faces were
    masked, the fitted softmax temperature, and the val / test / unseen results.

    Args:
        a: Parsed arguments: arch (backbone), epochs, batch, lr, no_mask (do not grey out faces, an
            ablation), drop_path (stochastic depth), mix (probability of CutMix/MixUp per batch),
            min_scale (smallest random crop), workers (data-loader processes) and out (run folder,
            default data/scene/model).
    """
    from .scene.train import train

    from .scene.train import MODEL_DIR

    m = train(arch=a.arch, epochs=a.epochs, batch=a.batch, lr=a.lr, mask=not a.no_mask, drop_path=a.drop_path,
              mix=a.mix, min_scale=a.min_scale, workers=a.workers, out_dir=Path(a.out) if a.out else MODEL_DIR)
    print(json.dumps({k: m[k] for k in ("arch", "mask_faces", "temperature", "val", "test", "unseen")}, indent=2))


def cmd_scene_export(a):
    """`wta scene-export`: re-export model.onnx from a training run's best.pt (needs torch).

    Args:
        a: Parsed arguments: dir (run folder holding best.pt and classes.json, default data/scene/model).
    """
    from .scene.train import MODEL_DIR, export_dir

    export_dir(Path(a.dir) if a.dir else MODEL_DIR)


def cmd_scene(a):
    """`wta scene`: guess the show from the whole frame with the scene classifier alone.

    Prints the k most likely shows with their calibrated probabilities.

    Args:
        a: Parsed arguments: image (path of the screenshot) and k (number of shows to print).
    """
    from .faces import FaceEngine, read_image
    from .scene.infer import SceneClassifier

    img = read_image(a.image)
    clf = SceneClassifier()
    # faces are only detected if the model was trained with them greyed out (then they are masked here too)
    boxes = [f.bbox.tolist() for f in FaceEngine().faces(img)] if clf.mask else None
    for s in clf.top_k(clf.probs(img, boxes), a.k):
        year = f" ({s.year})" if s.year else ""
        print(f"{s.prob:6.1%}  {s.name}{year}  [{s.key}]")


def cmd_show_eval(a):
    """`wta show-eval`: evaluate show inference (faces / scene / both) on held-out frames (show_eval.py).

    By default sweeps the scene weight SCENE_ALPHA and prints, per frame group, top-1 / top-3
    accuracy, how often the answer is confident (max P >= 50%) and how often that is right, and the
    mean log-likelihood of the right answer. With --tune-prior it instead grids PRIOR_POWER and
    P_OTHER at the current SCENE_ALPHA and prints the current and the chosen setting.

    Args:
        a: Parsed arguments: refresh (recompute the cached faces and classifier outputs) and
            tune_prior (run the prior grid instead of the alpha sweep).
    """
    from .show_eval import PRIOR_RESULTS, RESULTS, evaluate, tune_prior

    if a.tune_prior:
        out = tune_prior()
        print(f"chosen on val + unseen_tune: PRIOR_POWER={out['prior_power']} P_OTHER={out['p_other']} "
              f"(SCENE_ALPHA={out['alpha']})")
        # one line per (setting, frame group); confident_acc is None when no frame was confident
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
    # per frame group (val, unseen_tune, test, unseen_test): faces, scene and both at the chosen alpha
    for g, res in out["results"].items():
        print(f"\n{g}: {out['frames'][g]} frames, title answerable in {out['frames_with_answerable_title'][g]:.0%}")
        for name, s in res.items():
            ca = f"{s['confident_acc']:.1%}" if s["confident_acc"] is not None else "-"
            print(f"  {name:6s} top-1 {s['top1']:6.1%}  top-3 {s['top3']:6.1%}  ≥50% confident {s['confident']:6.1%}"
                  f" (right {ca})  log-lik {s['loglik']:.2f}")
    print(f"\nfull results: {RESULTS}")


def cmd_eval(a):
    """`wta eval`: evaluate the face matcher (evaluate.py) and print the parts that were run.

    Results are merged into data/eval/eval.json; failure contact sheets are written next to it.

    Args:
        a: Parsed arguments: parts (any of "photos", "frames", "testset") and refresh (recompute the
            cached face embeddings).
    """
    from .evaluate import RESULTS, evaluate

    out = evaluate(parts=a.parts, refresh=a.refresh)
    print(json.dumps({k: out[k] for k in a.parts if k in out}, indent=1))
    print(f"\nfull results: {RESULTS}  (failure sheets next to it)")


def cmd_serve(a):
    """`wta serve`: run the web app (app/server.py). Loads all models before it starts serving.

    Args:
        a: Parsed arguments: host and port to serve on.
    """
    import uvicorn

    from .app.server import create_app

    print(f"open http://{a.host}:{a.port}")
    uvicorn.run(create_app(), host=a.host, port=a.port, log_level="warning")


def cmd_bundle(a):
    """`wta bundle`: copy the app and its data into one folder for Hugging Face Spaces (app/bundle.py).

    Args:
        a: Parsed arguments: out (output folder; relative paths are taken from the repo root).
    """
    from .app.bundle import bundle

    bundle(Path(a.out))


def main(argv=None):
    """Parse the command line and run the chosen subcommand.

    Every subparser stores its handler with set_defaults(fn=...), so dispatch is a single call.

    Args:
        argv: Argument list without the program name; None reads sys.argv (the console-script case).
    """
    p = argparse.ArgumentParser(prog="wta", description="Who's That Actor?")
    sub = p.add_subparsers(required=True)

    # ---- gallery: actors, photos and templates from TMDb (proposal steps 1-2)
    g = sub.add_parser("gallery", help="build/extend the actor gallery from TMDb (resumable)")
    g.add_argument("--popular", type=int, default=2000, help="most popular actors to include")
    g.add_argument("--tv", type=int, default=0, help="also add main casts of the N most-voted TV shows")
    g.add_argument("--movies", type=int, default=0, help="also add main casts of the N most-voted movies")
    g.add_argument("--photos", type=int, default=5, help="max profile photos per actor")
    g.add_argument("--no-embed", action="store_true", help="only download (embed later / elsewhere)")
    g.set_defaults(fn=cmd_gallery)

    s = sub.add_parser("assemble", help="rebuild templates from already-embedded faces")
    s.set_defaults(fn=cmd_assemble)

    # ---- identify: one screenshot from the terminal (the same pipeline as the web app)
    i = sub.add_parser("identify", help="identify the actors in a screenshot")
    i.add_argument("image")
    i.add_argument("--show", help="restrict the search to this show/movie's cast")
    # k matches per face; threshold = cosine below which the best match counts as "not in the gallery"
    i.add_argument("-k", type=int, default=5)
    i.add_argument("--threshold", type=float, default=0.30)
    # gallery scoring: mean template, best single photo, or the average of the two
    i.add_argument("--mode", choices=["mean", "max", "both"], default="mean")
    i.add_argument("--no-shows", action="store_true",
                   help="faces only: skip show inference and cast re-ranking")
    i.add_argument("--no-scene", action="store_true",
                   help="infer the show from the faces only (skip the scene classifier)")
    # detector input size in px (larger finds smaller faces, slower)
    i.add_argument("--det-size", type=int, default=640)
    i.add_argument("--out", help="where to save the annotated image")
    i.set_defaults(fn=cmd_identify)

    # ---- label: the hand-labeling tool for the screenshot test set
    lb = sub.add_parser("label", help="run the test-set labeling tool (local web page)")
    lb.add_argument("--dir", help="test-set folder (default: testset/)")
    lb.add_argument("--host", default="127.0.0.1")
    lb.add_argument("--port", type=int, default=8770)
    lb.set_defaults(fn=cmd_label)

    # ---- scene classifier: dataset, training, export, and running it on one image (proposal step 3)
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

    # ---- evaluation: show inference (steps 4-5) and the face matcher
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

    # ---- web app and its deployment bundle (proposal step 6)
    sv = sub.add_parser("serve", help="run the web app")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8780)
    sv.set_defaults(fn=cmd_serve)

    bd = sub.add_parser("bundle", help="copy the app + the data it needs into a folder for Hugging Face Spaces")
    bd.add_argument("--out", default="build/space")
    bd.set_defaults(fn=cmd_bundle)

    # parse, then call the handler the chosen subparser registered
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
