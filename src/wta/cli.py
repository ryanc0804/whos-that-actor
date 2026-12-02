"""Command line entry point: `uv run wta <command>`."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)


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
    img = read_image(a.image)
    results = identify(img, engine, gallery, k=a.k, threshold=a.threshold, restrict=restrict, mode=a.mode)
    print(f"{len(results)} face(s) in {a.image}  (gallery: {len(gallery)} actors)")

    inf = None
    if results and restrict is None and not a.no_shows:
        from .shows import ShowIndex, infer_shows

        inf = infer_shows(results, ShowIndex(gallery), k=a.k)
        note = "" if inf.reranked else "  (one face: shown only, matches not re-ranked)"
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
    i.add_argument("--det-size", type=int, default=640)
    i.add_argument("--out", help="where to save the annotated image")
    i.set_defaults(fn=cmd_identify)

    lb = sub.add_parser("label", help="run the test-set labeling tool (local web page)")
    lb.add_argument("--dir", help="test-set folder (default: testset/)")
    lb.add_argument("--host", default="127.0.0.1")
    lb.add_argument("--port", type=int, default=8770)
    lb.set_defaults(fn=cmd_label)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
