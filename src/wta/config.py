"""Paths and settings. Everything bulky lives under data/ (gitignored).

Values come from environment variables, which can be set in a .env file at the repository root:

  WTA_DATA         where data/ lives (default: <repo>/data)
  TMDB_READ_TOKEN  TMDb API read access token (v4 "Bearer" token; preferred)
  TMDB_API_KEY     TMDb v3 API key, used only when no read token is set
  WTA_FACE_MODEL   InsightFace model pack name (default: buffalo_l)
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# src/wta/config.py -> parents[2] is the repository root
ROOT = Path(__file__).resolve().parents[2]
# load_dotenv does not override variables that are already set in the real environment
load_dotenv(ROOT / ".env")

DATA = Path(os.environ.get("WTA_DATA", ROOT / "data"))
TMDB_CACHE = DATA / "tmdb_cache"  # cached TMDb API responses (tmdb.TMDb.get)
PROFILE_IMAGES = DATA / "images" / "profiles"  # downloaded actor photos, one folder per TMDb person id
GALLERY_DIR = DATA / "gallery"  # selected.json, people.json, faces/*.npz, gallery.npz (see gallery.py)
OUTPUTS = DATA / "outputs"  # annotated images written by `wta identify`

TMDB_READ_TOKEN = os.environ.get("TMDB_READ_TOKEN", "").strip()
TMDB_API_KEY = os.environ.get("TMDB_API_KEY", "").strip()

# Face model pack from InsightFace (SCRFD-10G detector + ArcFace R50 trained on WebFace600K)
FACE_MODEL = os.environ.get("WTA_FACE_MODEL", "buffalo_l")
