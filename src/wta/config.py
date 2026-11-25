"""Paths and settings. Everything bulky lives under data/ (gitignored)."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

DATA = Path(os.environ.get("WTA_DATA", ROOT / "data"))
TMDB_CACHE = DATA / "tmdb_cache"
PROFILE_IMAGES = DATA / "images" / "profiles"
GALLERY_DIR = DATA / "gallery"
OUTPUTS = DATA / "outputs"

TMDB_READ_TOKEN = os.environ.get("TMDB_READ_TOKEN", "").strip()
TMDB_API_KEY = os.environ.get("TMDB_API_KEY", "").strip()

# Face model pack from InsightFace (SCRFD-10G detector + ArcFace R50 trained on WebFace600K)
FACE_MODEL = os.environ.get("WTA_FACE_MODEL", "buffalo_l")
