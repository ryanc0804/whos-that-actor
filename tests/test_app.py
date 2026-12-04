"""Tests for the web app: credit filtering, the Spaces bundle's people.json slimming, and the API routes.

The routes are tested against a stub pipeline, so no models or gallery files are needed.
"""

import cv2
import numpy as np
from fastapi.testclient import TestClient

from wta.app.bundle import slim_people
from wta.app.server import acting_credits, create_app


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


class StubPipeline:
    """Stands in for the real models: records what the route passed."""

    def __init__(self):
        """Fake gallery of 3 actors and index of 5 titles (only their lengths are used), no classifier."""
        self.gallery = [0] * 3
        self.index = [0] * 5
        self.clf = None
        self.load_seconds = 0.0
        self.calls = []

    def run(self, img, use_shows=True, use_scene=True):
        """Record the decoded image's shape and the two switches; return an empty result."""
        self.calls.append((img.shape, use_shows, use_scene))
        return {"faces": [], "titles": []}

    def person(self, pid):
        """Echo the requested id, to check the path parameter reaches the pipeline."""
        return {"id": pid}


def test_routes():
    """Health, page, identify (downscaling, form switches, bad image -> 400) and person routes."""
    pipe = StubPipeline()
    client = TestClient(create_app(pipe))
    assert client.get("/api/health").json()["actors"] == 3
    assert "Who's That Actor?" in client.get("/").text

    # a 4000x2000 upload with show context on and the scene classifier off
    big = np.zeros((2000, 4000, 3), np.uint8)
    ok, png = cv2.imencode(".png", big)
    r = client.post("/api/identify", files={"image": ("a.png", png.tobytes())}, data={"shows": "1", "scene": "0"})
    assert r.status_code == 200
    assert pipe.calls == [((960, 1920, 3), True, False)]  # downscaled to 1920 on the long side

    assert client.post("/api/identify", files={"image": ("a.png", b"not an image")}).status_code == 400
    assert client.get("/api/person/42").json() == {"id": 42}
