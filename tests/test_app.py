"""Tests for the web app: credit filtering, the Spaces bundle's people.json slimming, and the API routes.

The routes are tested against a stub pipeline, so no models or gallery files are needed.
"""

import cv2
import numpy as np
from fastapi.testclient import TestClient

from wta.app.bundle import slim_people
from wta.app.server import TitleSearch, acting_credits, create_app


def _c(title, cid, character="", media="tv", self_=False, popularity=1.0):
    """Make one credit in the people.json format (tmdb.slim_credit's fields)."""
    return {"media_type": media, "id": cid, "title": title, "character": character, "year": 2020,
            "episodes": 3, "popularity": popularity, "poster_path": None, "self": self_}


# one actor whose credits cover every filtering rule: a repeated title, a self credit, a cameo under her
# own name, a movie, and a media type that is neither TV nor movie
PERSON = {"name": "Jane Doe", "profile_path": "/p.jpg", "credits": [
    _c("Show A", 1, "Detective"), _c("Show A", 1, "Detective (voice)"), _c("Talk Show", 2, "Herself", self_=True),
    _c("Sketch Show", 3, "Jane Doe"), _c("Movie B", 4, "Lead", media="movie"), _c("Podcast", 5, media="person")]}


def test_acting_credits_drop_self_cameos_and_duplicates():
    """acting_credits keeps one credit per title; drops self credits, own-name cameos and non-TV/movie media."""
    out = acting_credits(PERSON)
    assert [c["key"] for c in out] == ["tv:1", "movie:4"]


def test_slim_people_keeps_what_the_app_needs():
    """slim_people keeps only the fields the app reads and drops self credits (and the "self" flag)."""
    slim = slim_people({"7": PERSON | {"photos": ["/a.jpg"], "n_photos_available": 9}})["7"]
    assert set(slim) == {"name", "gender", "popularity", "profile_path", "credits"}
    assert len(slim["credits"]) == 5 and "self" not in slim["credits"][0]


def _t(key, title, year, popularity):
    """One title in the ShowIndex.meta format."""
    media, tid = key.split(":")
    return {"key": key, "media_type": media, "id": int(tid), "title": title, "year": year, "popularity": popularity}


TITLES = [_t("tv:1", "Walking Dead: Texas", 2023, 1.0), _t("tv:2", "Fear the Walking Dead", 2015, 50.0),
          _t("tv:3", "The Walking Dead", 2010, 100.0), _t("tv:4", "Grey's Anatomy", 2005, 80.0),
          _t("tv:5", "Lost in Space", 2018, 200.0), _t("tv:6", "Lost", 2004, 60.0),
          _t("movie:7", "Spider-Man", 2002, 90.0), _t("movie:8", "Amélie", 2001, 30.0)]


def test_title_search_ranks_exact_then_prefix_then_contains():
    """Exact names (a leading "The" optional) come first, then prefixes, then other matches, by popularity."""
    search = TitleSearch(TITLES, np.arange(len(TITLES)), {"tv:3": "/twd.jpg"})
    hits = search("walking dead")
    assert [h["key"] for h in hits] == ["tv:3", "tv:1", "tv:2"]
    assert hits[0] == {"key": "tv:3", "title": "The Walking Dead", "year": 2010, "media_type": "tv", "cast": 2,
                       "poster_path": "/twd.jpg"}
    assert [h["key"] for h in search("lost")] == ["tv:6", "tv:5"]  # the exact name beats a more popular prefix
    assert search("greys")[0]["key"] == "tv:4"  # apostrophes don't matter
    assert search("spider man")[0]["key"] == search("spiderman")[0]["key"] == "movie:7"  # neither does punctuation
    assert search("amelie")[0]["key"] == "movie:8"  # nor accents
    assert search("w") == [] and search("zzz") == [] and len(search("a", 1)) == 0
    assert len(search("walking", limit=2)) == 2


class StubIndex:
    """Fake title index: only len() and .keys (title key -> number) are used by the routes."""

    def __init__(self):
        """Index the TITLES."""
        self.keys = {t["key"]: i for i, t in enumerate(TITLES)}

    def __len__(self):
        """Number of titles."""
        return len(TITLES)


class StubPipeline:
    """Stands in for the real models: records what the route passed."""

    def __init__(self):
        """Fake gallery of 3 actors (only its length is used), the TITLES index, no classifier."""
        self.gallery = [0] * 3
        self.index = StubIndex()
        self.search = TitleSearch(TITLES, np.zeros(len(TITLES), np.int32), {})
        self.clf = None
        self.load_seconds = 0.0
        self.calls = []

    def run(self, img, use_shows=True, use_scene=True, title=None):
        """Record the decoded image's shape, the two switches and the named title; return an empty result."""
        self.calls.append((img.shape, use_shows, use_scene, title))
        return {"faces": [], "titles": []}

    def person(self, pid):
        """Echo the requested id, to check the path parameter reaches the pipeline."""
        return {"id": pid}


def test_routes():
    """Health, page, identify (downscaling, form switches, named title, bad input -> 400), titles and person routes."""
    pipe = StubPipeline()
    client = TestClient(create_app(pipe))
    assert client.get("/api/health").json()["actors"] == 3
    assert "Who's That Actor?" in client.get("/").text

    # a 4000x2000 upload with show context on and the scene classifier off
    big = np.zeros((2000, 4000, 3), np.uint8)
    ok, png = cv2.imencode(".png", big)
    r = client.post("/api/identify", files={"image": ("a.png", png.tobytes())}, data={"shows": "1", "scene": "0"})
    assert r.status_code == 200
    assert pipe.calls == [((960, 1920, 3), True, False, None)]  # downscaled to 1920 on the long side

    # a named title is passed on; one the app doesn't know is refused
    small = cv2.imencode(".png", np.zeros((10, 10, 3), np.uint8))[1].tobytes()
    assert client.post("/api/identify", files={"image": ("a.png", small)}, data={"title": "tv:3"}).status_code == 200
    assert pipe.calls[-1][3] == "tv:3"
    assert client.post("/api/identify", files={"image": ("a.png", small)}, data={"title": "tv:999"}).status_code == 400

    assert client.post("/api/identify", files={"image": ("a.png", b"not an image")}).status_code == 400
    assert [t["key"] for t in client.get("/api/titles", params={"q": "walking dead", "limit": 1}).json()] == ["tv:3"]
    assert client.get("/api/person/42").json() == {"id": 42}
