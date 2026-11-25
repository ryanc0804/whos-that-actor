# Who's That Actor?

CAP 5415 term project. Paste a TV/movie screenshot and, for each face, get the most likely actors
and what else they've been in.

## Setup

```bash
uv sync                      # Python 3.12 env + deps (InsightFace, onnxruntime, OpenCV)
cp .env.example .env         # then paste your TMDb API Read Access Token into .env
```

The InsightFace `buffalo_l` models (~280 MB) download to `~/.insightface` on first use.
They are licensed for non-commercial research use only.

## Usage

```bash
uv run wta gallery --popular 2000          # build the actor gallery (resumable; re-run to extend)
uv run wta gallery --popular 2000 --tv 150 --movies 300   # + main casts of well-known titles
uv run wta identify screenshot.png         # top-5 actors per face + annotated image in data/outputs/
uv run wta identify screenshot.png --show "The Bear"      # restrict to one cast (upper bound)
uv run pytest
```

`--no-embed` only downloads the photos, so the embedding step can run on another machine
(copy `data/` over and run `wta gallery` there with the same arguments).

## Layout

| Path | What |
|---|---|
| `src/wta/tmdb.py` | TMDb client: rate limit, retries, on-disk JSON cache |
| `src/wta/faces.py` | InsightFace wrapper: SCRFD detection + ArcFace 512-d embeddings |
| `src/wta/gallery.py` | gallery build: select → fetch → photos → embed → assemble (cleaned templates) |
| `src/wta/match.py` | cosine matching, top-k, unknown threshold, cast restriction |
| `src/wta/cli.py` | `wta` command |
| `data/` (gitignored) | TMDb cache, photos, embeddings, gallery |

## Progress vs. proposal

- [x] 1. Face detection + embeddings (pretrained InsightFace)
- [x] 2. Actor matching: gallery templates, top-k, unknown threshold (threshold not tuned yet)
- [ ] Test set: ~200–300 labeled faces from 10–15 shows
- [ ] 3. Scene → show classifier (PyTorch, ImageNet backbone; train on GPU PC)
- [ ] 4. Show inference from multiple faces (shared credits)
- [ ] 5. Combine scene + multi-face evidence, re-rank by cast; optional show name
- [ ] 6. Web app (React/Vite + FastAPI, Hugging Face Spaces)
- [ ] 7. (optional) Fine-tune ArcFace on TV-style faces
- [ ] Evaluation + failure analysis
