"""Small TMDb API client: auth, rate limiting, retries, and an on-disk JSON cache.

Docs: https://developer.themoviedb.org/reference
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

import requests

from . import config

API = "https://api.themoviedb.org/3"
IMG = "https://image.tmdb.org/t/p"

# Genres that are not scripted acting: their credits are mostly "Self" appearances
# and would make every pair of actors look like they share a show.
NON_SCRIPTED_TV_GENRES = {10763, 10764, 10767}  # News, Reality, Talk
SELF_WORDS = ("self", "himself", "herself", "themselves", "narrator", "host", "voice")


class TMDbError(RuntimeError):
    pass


class TMDb:
    def __init__(self, cache_dir: Path = config.TMDB_CACHE, max_rps: float = 35.0):
        if not (config.TMDB_READ_TOKEN or config.TMDB_API_KEY):
            raise TMDbError("No TMDb credentials: set TMDB_READ_TOKEN (or TMDB_API_KEY) in .env")
        self.cache_dir = cache_dir
        self.s = requests.Session()
        self.s.headers["Accept"] = "application/json"
        if config.TMDB_READ_TOKEN:
            self.s.headers["Authorization"] = f"Bearer {config.TMDB_READ_TOKEN}"
        self._min_gap = 1.0 / max_rps
        self._lock = threading.Lock()
        self._next_slot = 0.0

    # ---- low level -------------------------------------------------------
    def _throttle(self):
        with self._lock:
            now = time.monotonic()
            wait = self._next_slot - now
            self._next_slot = max(now, self._next_slot) + self._min_gap
        if wait > 0:
            time.sleep(wait)

    def _cache_path(self, path: str, params: dict) -> Path:
        key = json.dumps([path, sorted(params.items())], sort_keys=True)
        h = hashlib.sha1(key.encode()).hexdigest()[:16]
        bucket = path.strip("/").split("/")[0]
        return self.cache_dir / bucket / f"{h}.json"

    def get(self, path: str, use_cache: bool = True, **params) -> dict:
        cp = self._cache_path(path, params)
        if use_cache and cp.exists():
            return json.loads(cp.read_text())
        q = dict(params)
        if not config.TMDB_READ_TOKEN:
            q["api_key"] = config.TMDB_API_KEY
        for attempt in range(6):
            self._throttle()
            try:
                r = self.s.get(f"{API}{path}", params=q, timeout=20)
            except requests.RequestException:
                time.sleep(2**attempt)
                continue
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(float(r.headers.get("Retry-After", 2**attempt)))
                continue
            if r.status_code == 401:
                raise TMDbError("TMDb rejected the credentials (401). Check TMDB_READ_TOKEN in .env")
            if r.status_code == 404:
                return {}
            r.raise_for_status()
            data = r.json()
            cp.parent.mkdir(parents=True, exist_ok=True)
            cp.write_text(json.dumps(data))
            return data
        raise TMDbError(f"gave up on {path} {params}")

    def download_image(self, file_path: str, dest: Path, size: str = "h632") -> Path | None:
        if dest.exists() and dest.stat().st_size > 0:
            return dest
        for attempt in range(4):
            try:
                r = self.s.get(f"{IMG}/{size}{file_path}", timeout=30,
                               headers={"Authorization": None})  # CDN needs no auth
                if r.status_code == 404:
                    return None
                r.raise_for_status()
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(".part")
                tmp.write_bytes(r.content)
                tmp.rename(dest)
                return dest
            except requests.RequestException:
                time.sleep(2**attempt)
        return None

    # ---- endpoints -------------------------------------------------------
    def popular_people(self, page: int) -> list[dict]:
        return self.get("/person/popular", page=page, language="en-US").get("results", [])

    def person(self, person_id: int) -> dict:
        """Details + all profile photos + full movie/TV credits in one request."""
        return self.get(f"/person/{person_id}", append_to_response="images,combined_credits",
                        language="en-US")

    def search_tv(self, query: str) -> list[dict]:
        return self.get("/search/tv", query=query, include_adult="false").get("results", [])

    def search_movie(self, query: str) -> list[dict]:
        return self.get("/search/movie", query=query, include_adult="false").get("results", [])

    def tv_cast(self, tv_id: int) -> list[dict]:
        """Everyone who appeared in any season (aggregate_credits)."""
        return self.get(f"/tv/{tv_id}/aggregate_credits").get("cast", [])

    def movie_cast(self, movie_id: int) -> list[dict]:
        return self.get(f"/movie/{movie_id}/credits").get("cast", [])

    def discover(self, media: str, page: int) -> list[dict]:
        """Well-known English-language titles, most-voted first (a stable 'canon', unlike /popular)."""
        return self.get(f"/discover/{media}", page=page, sort_by="vote_count.desc",
                        with_original_language="en", include_adult="false").get("results", [])


def is_self_credit(credit: dict) -> bool:
    ch = (credit.get("character") or "").lower()
    if any(w in ch for w in SELF_WORDS):
        return True
    return bool(NON_SCRIPTED_TV_GENRES & set(credit.get("genre_ids") or []))


def slim_credit(c: dict) -> dict:
    """The fields we keep per credit (for filmography display + show inference)."""
    media = c.get("media_type")
    date = c.get("first_air_date") if media == "tv" else c.get("release_date")
    return {
        "media_type": media,
        "id": c.get("id"),
        "title": c.get("name") if media == "tv" else c.get("title"),
        "character": c.get("character") or "",
        "year": int(date[:4]) if date and date[:4].isdigit() else None,
        "episodes": c.get("episode_count"),
        "popularity": round(c.get("popularity") or 0.0, 2),
        "poster_path": c.get("poster_path"),
        "self": is_self_credit(c),
    }
