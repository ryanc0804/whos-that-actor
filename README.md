# Who's That Actor?

CAP 5415 term project. Paste a TV/movie screenshot and, for each face, get the most likely actors
and what else they've been in.

## Setup

```bash
uv sync                      # Python 3.12 env + deps (InsightFace, onnxruntime, OpenCV)
uv sync --extra gpu          # instead, on an NVIDIA machine: adds CUDA + cuDNN wheels (~1.5 GB)
cp .env.example .env         # then paste your TMDb API Read Access Token into .env
```

Windows/Linux get `onnxruntime-gpu`, which runs on CPU unless CUDA is present (the `gpu` extra,
or a system install with `CUDA_PATH` set). `WTA_DEVICE=cpu` forces CPU. On an RTX 5060 Ti, detection
is ~6× and embedding ~18× faster than CPU. Plain `uv run` keeps the extra; a bare `uv sync`
removes it, so repeat `--extra gpu` when re-syncing.

The InsightFace `buffalo_l` models (~280 MB) download to `~/.insightface` on first use.
They are licensed for non-commercial research use only.

## Usage

```bash
uv run wta gallery --popular 2000          # build the actor gallery (resumable; re-run to extend)
uv run wta gallery --popular 2000 --tv 150 --movies 300   # + main casts of well-known titles
uv run wta identify screenshot.png         # likely show + top-5 actors per face + annotated image in data/outputs/
uv run wta identify screenshot.png --no-shows             # faces only (no show inference / re-ranking)
uv run wta identify screenshot.png --show "The Bear"      # restrict to one cast (upper bound)
uv run wta label                           # test-set labeling tool -> http://127.0.0.1:8770
uv run pytest
```

`--no-embed` only downloads the photos, so the embedding step can run on another machine
(copy `data/` over and run `wta gallery` there with the same arguments).

## Labeling the test set

`uv run wta label`, then open http://127.0.0.1:8770 in any browser.

1. Search the show/movie at the top; add season + episode if known (that episode's credits,
   guest stars included, are listed first).
2. Paste screenshots (`Ctrl+V`) or drop image files. Faces are detected automatically
   (SCRFD at 960 px; faces under 20 px are skipped).
3. For each face click the actor in the cast list. **Extra** = uncredited/background,
   **Can't tell** = you don't know, **Not a face** = false detection. Keys: `1`–`3` take a
   suggestion, `E`/`U`/`F`, `Tab` next face, `[` `]` previous/next screenshot.
4. Tick what makes a face hard (`profile`, `dark`, `blur`, `occluded`, `makeup`, `age_gap`)
   and bump "faces the detector missed" when someone visible got no box. These feed the
   failure analysis.

Labels autosave to `testset/labels.json` (tracked in git); screenshots go to `testset/images/`
(not tracked; back them up). Suggestions come from the matcher being evaluated, restricted to
the cast and hidden below 0.2 similarity. Always confirm against the photos so the labels
aren't biased toward the model's answers.

## Layout

| Path | What |
|---|---|
| `src/wta/tmdb.py` | TMDb client: rate limit, retries, on-disk JSON cache |
| `src/wta/faces.py` | InsightFace wrapper: SCRFD detection + ArcFace 512-d embeddings |
| `src/wta/gallery.py` | gallery build: select → fetch → photos → embed → assemble (cleaned templates) |
| `src/wta/match.py` | cosine matching, top-k, unknown threshold, cast restriction |
| `src/wta/shows.py` | show inference from all faces' candidates + shared credits; cast re-ranking |
| `src/wta/labeler/` | test-set labeling tool (FastAPI + one static page) |
| `src/wta/cli.py` | `wta` command |
| `data/` (gitignored) | TMDb cache, photos, embeddings, gallery |

## Progress vs. proposal

- [x] 1. Face detection + embeddings (pretrained InsightFace)
- [x] 2. Actor matching: gallery templates, top-k, unknown threshold (threshold not tuned yet).
      Current gallery: 2,867 actors / 10,683 photos (`--popular 2000 --tv 50`, ~75 min on a
      laptop CPU). TMDb photos are clean: the median photo-to-rest similarity is 0.78, and only
      3 photos were dropped as a different person. On the No Way Home cast poster, 11/12 faces
      are named correctly. The miss is a 27 px face (probably Jamie Foxx, who isn't in the gallery)
      and is correctly flagged unknown.
- [ ] Test set: ~200–300 labeled faces from 10–15 shows (labeling tool done, labels not yet)
- [ ] 3. Scene → show classifier (PyTorch, ImageNet backbone; train on GPU PC)
- [x] 4. Show inference from multiple faces (`shows.py`; model in its docstring). Each face's
      match scores become a distribution over actors; each title is scored by how well its cast
      (weighted by episode share) explains every face at once, then each face is re-ranked by
      averaging over titles. Self/voice credits and unreleased titles are ignored. On 144 TMDb
      episode stills from 12 shows (6 not in the gallery's seed casts), with 2+ faces the right
      show is top-1 in 50/62 and top-3 in 57/62; guesses at ≥50% are right 30/31 (the miss:
      Big Bang Theory → Roseanne, where both recognized actors starred in both). One face alone
      is never confident (correct: actors have dozens of credits). Parameters are untuned
      (temperature, out score, ρ, prior); tune on the test set.
- [ ] 5. Combine scene + multi-face evidence, re-rank by cast (re-ranking done in step 4; the
      scene classifier plugs in as `infer_shows(log_prior=...)`); optional show name done (`--show`)
- [ ] 6. Web app (React/Vite + FastAPI, Hugging Face Spaces)
- [ ] 7. (optional) Fine-tune ArcFace on TV-style faces
- [ ] Evaluation + failure analysis
