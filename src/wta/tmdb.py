"""Small TMDb API client: auth, rate limiting, retries, and an on-disk JSON cache.

TMDb (The Movie Database) supplies everything the gallery and the scene dataset are built from:
popular actors, cast lists, actor photos, filmographies and episode stills. Every successful API
response is cached on disk, so re-running a build step only requests what is not cached yet.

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

API = "https://api.themoviedb.org/3"  # JSON API (v3 endpoints)
IMG = "https://image.tmdb.org/t/p"  # image CDN: IMG/<size>/<file_path>

# Genres that are not scripted acting: their credits are mostly "Self" appearances
# and would make every pair of actors look like they share a show.
NON_SCRIPTED_TV_GENRES = {10763, 10764, 10767}  # News, Reality, Talk
# Character-name substrings that mark a credit where the person plays no on-screen character: appearing
# as themselves, hosting, narrating, or a voice role (the actor's face is not on screen).
SELF_WORDS = ("self", "himself", "herself", "themselves", "narrator", "host", "voice")


class TMDbError(RuntimeError):
    """TMDb could not be used: missing or rejected credentials, or a request that kept failing."""

    pass


class TMDb:
    """TMDb API client, safe to share between threads.

    Authenticates with the v4 read access token (Authorization: Bearer header) when one is set,
    otherwise with the v3 API key as a query parameter. Requests from all threads are spaced at least
    1 / max_rps seconds apart.

    Attributes:
        cache_dir: root folder of the JSON response cache.
        s: the requests.Session carrying the auth and Accept headers.
    """

    def __init__(self, cache_dir: Path = config.TMDB_CACHE, max_rps: float = 35.0):
        """Set up the HTTP session and the rate limiter.

        Args:
            cache_dir: where API responses are cached.
            max_rps: maximum requests per second, across all threads.

        Raises:
            TMDbError: if neither TMDB_READ_TOKEN nor TMDB_API_KEY is configured.
        """
        if not (config.TMDB_READ_TOKEN or config.TMDB_API_KEY):
            raise TMDbError("No TMDb credentials: set TMDB_READ_TOKEN (or TMDB_API_KEY) in .env")
        self.cache_dir = cache_dir
        self.s = requests.Session()
        self.s.headers["Accept"] = "application/json"
        if config.TMDB_READ_TOKEN:
            self.s.headers["Authorization"] = f"Bearer {config.TMDB_READ_TOKEN}"
        self._min_gap = 1.0 / max_rps  # seconds between two requests
        self._lock = threading.Lock()
        self._next_slot = 0.0  # time.monotonic() at which the next request may start

    # ---- low level -------------------------------------------------------
    def _throttle(self):
        """Block until this thread may send its next request (rate limiting across threads).

        Each caller reserves the next free time slot under the lock and moves the slot forward by
        _min_gap, then sleeps outside the lock until its slot arrives. Threads are therefore spaced
        _min_gap apart without any thread holding the lock while it sleeps.
        """
        with self._lock:
            now = time.monotonic()
            wait = self._next_slot - now  # negative if the reserved slot is already in the past
            # an idle client restarts from now rather than "saving up" missed slots for a burst
            self._next_slot = max(now, self._next_slot) + self._min_gap
        if wait > 0:
            time.sleep(wait)

    def _cache_path(self, path: str, params: dict) -> Path:
        """Cache file for one API request.

        Args:
            path: API path, e.g. "/person/287".
            params: query parameters (without the API key, so the cache does not depend on credentials).

        Returns:
            <cache_dir>/<first path segment>/<16 hex digits of sha1(path + sorted params)>.json. The first
            path segment ("person", "tv", "search", ...) splits the cache into folders by endpoint.
        """
        # sorted params so the same request always maps to the same file, whatever the kwarg order
        key = json.dumps([path, sorted(params.items())], sort_keys=True)
        h = hashlib.sha1(key.encode()).hexdigest()[:16]
        bucket = path.strip("/").split("/")[0]
        return self.cache_dir / bucket / f"{h}.json"

    def get(self, path: str, use_cache: bool = True, **params) -> dict:
        """GET an API endpoint, with caching, rate limiting and retries.

        Network errors, 429 (rate limited) and 5xx responses are retried up to 6 attempts in total,
        waiting 1, 2, 4, ... seconds (or the server's Retry-After) between them. Successful responses
        are written to the cache; 404s are not.

        Args:
            path: API path after the version, e.g. "/person/287".
            use_cache: return the cached response if there is one. With False the request is always
                sent (and the cache is refreshed).
            **params: query parameters.

        Returns:
            The parsed JSON response, or {} if TMDb answered 404 (not found).

        Raises:
            TMDbError: on 401 (credentials rejected), or when every attempt failed.
            requests.HTTPError: on any other 4xx status.
        """
        cp = self._cache_path(path, params)
        if use_cache and cp.exists():
            return json.loads(cp.read_text())
        q = dict(params)
        if not config.TMDB_READ_TOKEN:
            q["api_key"] = config.TMDB_API_KEY  # v3 auth goes in the query string
        for attempt in range(6):
            self._throttle()
            try:
                r = self.s.get(f"{API}{path}", params=q, timeout=20)
            except requests.RequestException:
                time.sleep(2**attempt)  # connection problem: exponential backoff, then retry
                continue
            if r.status_code == 429 or r.status_code >= 500:
                # rate limited or server error: wait as long as the server asks (else back off), retry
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
        """Download one image from TMDb's image CDN.

        The image CDN is separate from the API, so this does not go through _throttle. Up to 4 attempts
        with exponential backoff.

        Args:
            file_path: TMDb image path, e.g. "/abc123.jpg".
            dest: local file to write. Nothing is downloaded if it already exists and is non-empty.
            size: TMDb size code, e.g. "h632" (profile photos 632 px tall), "w780", "original".

        Returns:
            dest on success (or if it was already there), None if the image does not exist (404) or
            every attempt failed.
        """
        if dest.exists() and dest.stat().st_size > 0:
            return dest
        for attempt in range(4):
            try:
                # a None header value removes the session's Authorization header for this request
                r = self.s.get(f"{IMG}/{size}{file_path}", timeout=30,
                               headers={"Authorization": None})  # CDN needs no auth
                if r.status_code == 404:
                    return None
                r.raise_for_status()
                dest.parent.mkdir(parents=True, exist_ok=True)
                # write to a temporary name first so an interrupted download never looks complete
                tmp = dest.with_suffix(".part")
                tmp.write_bytes(r.content)
                tmp.rename(dest)
                return dest
            except requests.RequestException:
                time.sleep(2**attempt)
        return None

    # ---- endpoints -------------------------------------------------------
    def popular_people(self, page: int) -> list[dict]:
        """One page (20 people) of /person/popular, ranked by TMDb's current popularity score.

        Args:
            page: 1-based page number (TMDb serves up to 500).

        Returns:
            Person summaries (id, name, adult, known_for_department, ...); empty past the last page.
        """
        return self.get("/person/popular", page=page, language="en-US").get("results", [])

    def person(self, person_id: int) -> dict:
        """Details + all profile photos + full movie/TV credits in one request.

        Args:
            person_id: TMDb person id.

        Returns:
            The person details with "images" (["profiles"] lists the photos) and "combined_credits"
            (["cast"] lists every movie and TV acting credit) appended; {} if the person does not exist.
        """
        return self.get(f"/person/{person_id}", append_to_response="images,combined_credits",
                        language="en-US")

    def search_tv(self, query: str) -> list[dict]:
        """Search TV shows by name.

        Args:
            query: show name.

        Returns:
            The first page of matching shows in TMDb's order (callers take the first as the match);
            adult titles excluded.
        """
        return self.get("/search/tv", query=query, include_adult="false").get("results", [])

    def search_movie(self, query: str) -> list[dict]:
        """Search movies by title.

        Args:
            query: movie title.

        Returns:
            The first page of matching movies in TMDb's order (callers take the first as the match);
            adult titles excluded.
        """
        return self.get("/search/movie", query=query, include_adult="false").get("results", [])

    def tv_cast(self, tv_id: int) -> list[dict]:
        """Everyone who appeared in any season (aggregate_credits).

        Args:
            tv_id: TMDb TV show id.

        Returns:
            Cast entries (id, name, known_for_department, total_episode_count, roles, ...).
        """
        return self.get(f"/tv/{tv_id}/aggregate_credits").get("cast", [])

    def movie_cast(self, movie_id: int) -> list[dict]:
        """Cast list of a movie.

        Args:
            movie_id: TMDb movie id.

        Returns:
            Cast entries (id, name, character, order = billing position, ...).
        """
        return self.get(f"/movie/{movie_id}/credits").get("cast", [])

    def discover(self, media: str, page: int) -> list[dict]:
        """Well-known English-language titles, most-voted first (a stable 'canon', unlike /popular).

        Args:
            media: "tv" or "movie".
            page: 1-based page number (20 titles per page).

        Returns:
            Title summaries (id, name or title, ...); empty past the last page.
        """
        return self.get(f"/discover/{media}", page=page, sort_by="vote_count.desc",
                        with_original_language="en", include_adult="false").get("results", [])


def is_self_credit(credit: dict) -> bool:
    """Whether a credit is not a scripted on-screen role.

    Such credits are dropped from show inference (shows.ShowIndex): a talk-show appearance would link
    the actor to everyone else who was ever a guest.

    Args:
        credit: one entry of a TMDb combined_credits cast list.

    Returns:
        True if the character name contains any of SELF_WORDS (case-insensitive substring match, so a
        character named e.g. "Ghost" also counts, through "host"), or the title has a non-scripted TV
        genre (news, reality, talk).
    """
    ch = (credit.get("character") or "").lower()
    if any(w in ch for w in SELF_WORDS):
        return True
    return bool(NON_SCRIPTED_TV_GENRES & set(credit.get("genre_ids") or []))


def slim_credit(c: dict) -> dict:
    """The fields we keep per credit (for filmography display + show inference).

    Args:
        c: one entry of a TMDb combined_credits cast list (movie or TV).

    Returns:
        A dict with media_type ("movie" or "tv"), id (title id), title, character, year (of release or
        first air date; None if unknown), episodes (TV episode count, None for movies), popularity
        (of the title), poster_path, and self (is_self_credit).
    """
    media = c.get("media_type")
    # TV and movie credits name their fields differently: first_air_date/name vs release_date/title
    date = c.get("first_air_date") if media == "tv" else c.get("release_date")
    return {
        "media_type": media,
        "id": c.get("id"),
        "title": c.get("name") if media == "tv" else c.get("title"),
        "character": c.get("character") or "",
        "year": int(date[:4]) if date and date[:4].isdigit() else None,  # dates are "YYYY-MM-DD" or ""
        "episodes": c.get("episode_count"),
        "popularity": round(c.get("popularity") or 0.0, 2),
        "poster_path": c.get("poster_path"),
        "self": is_self_credit(c),
    }
