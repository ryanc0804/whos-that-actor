"""`wta bundle`: copy the app and the data it needs into one folder for a Hugging Face Space.

    build/space/
      Dockerfile, README.md (Space card), pyproject.toml, uv.lock, .python-version, src/
      .dockerignore                  keeps __pycache__ out of the image
      data/gallery/gallery.npz       templates (~27 MB)
      data/gallery/people.json       names, photos, credits; self credits and unused fields dropped (~30 MB)
      data/scene/model/              model.onnx (~311 MB) + classes.json

Dockerfile and README.md come from deploy/. The image sets WTA_DATA to the bundled data/ folder,
so the app finds the gallery and the scene model there; nothing else from data/ (TMDb cache,
profile photos, per-photo embeddings) is needed at runtime.

Then upload the folder (large files go through Git LFS / Xet automatically):

    uvx --from huggingface_hub hf auth login
    uvx --from huggingface_hub hf repo create <user>/whos-that-actor --repo-type space --space-sdk docker
    uvx --from huggingface_hub hf upload <user>/whos-that-actor build/space . --repo-type space

Or test the image locally: docker build -t wta build/space && docker run -p 7860:7860 wta
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from .. import config

# the per-credit fields the app reads: filmography display (server.Pipeline.person) and show inference
CREDIT_FIELDS = ("media_type", "id", "title", "character", "year", "episodes", "popularity", "poster_path")


def slim_people(people: dict) -> dict:
    """Shrink people.json to what the deployed app reads.

    Keeps name, gender, popularity and profile_path per actor, drops credits flagged "self"
    (talk shows, hosting, voice work: the app never shows or scores them) and keeps only
    CREDIT_FIELDS per remaining credit. The "self" flag itself is dropped too, since every kept
    credit would have it False.

    Args:
        people: The full people.json mapping, person id (str) -> TMDb record.

    Returns:
        The same ids mapped to the slimmed records.
    """
    return {pid: {"name": p.get("name"), "gender": p.get("gender"), "popularity": p.get("popularity"),
                  "profile_path": p.get("profile_path"),
                  "credits": [{f: c.get(f) for f in CREDIT_FIELDS} for c in p.get("credits", []) if not c.get("self")]}
            for pid, p in people.items()}


def bundle(out: Path) -> Path:
    """Write the Space folder (layout in the module docstring), replacing it if it exists.

    The scene classifier is optional: without data/scene/model/model.onnx the bundle is still made
    and the Space guesses shows from the faces only. Prints the folder's total size.

    Args:
        out: Output folder; a relative path is taken from the repo root (config.ROOT).

    Returns:
        The absolute path of the folder.
    """
    from ..gallery import GALLERY, PEOPLE
    from ..scene.infer import MODEL_DIR

    # start from an empty folder so files from an older bundle can't linger
    root = config.ROOT
    out = out if out.is_absolute() else root / out
    if out.exists():
        shutil.rmtree(out)
    (out / "data/gallery").mkdir(parents=True)
    (out / "data/scene/model").mkdir(parents=True)

    # code and build files: the Dockerfile and Space card from deploy/, the locked environment, src/
    shutil.copy(root / "deploy/Dockerfile", out / "Dockerfile")
    shutil.copy(root / "deploy/SPACE_README.md", out / "README.md")
    for f in ("pyproject.toml", "uv.lock", ".python-version"):
        shutil.copy(root / f, out / f)
    shutil.copytree(root / "src", out / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (out / ".dockerignore").write_text("**/__pycache__\n")

    # data: the gallery templates as is, people.json slimmed and written without whitespace
    shutil.copy(GALLERY, out / "data/gallery/gallery.npz")
    people = slim_people(json.loads(PEOPLE.read_text()))
    (out / "data/gallery/people.json").write_text(json.dumps(people, separators=(",", ":")))
    # the scene classifier, if one has been trained
    if (MODEL_DIR / "model.onnx").exists():
        for f in ("model.onnx", "classes.json"):
            shutil.copy(MODEL_DIR / f, out / "data/scene/model" / f)
    else:
        print(f"note: no scene classifier at {MODEL_DIR}; the Space will guess shows from faces only")

    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"bundle: {out}  ({size:.0f} MB)")
    return out
