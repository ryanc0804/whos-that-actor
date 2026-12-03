# Who's That Actor?

CAP 5415 term project. Paste a TV/movie screenshot and, for each face, get the most likely actors
and what else they've been in.

## Setup

```bash
uv sync                      # Python 3.12 env + deps (InsightFace, onnxruntime, OpenCV)
uv sync --extra gpu          # instead, on an NVIDIA machine: adds CUDA + cuDNN wheels (~1.5 GB)
uv sync --extra gpu --extra train   # also PyTorch (CUDA 13), only to train the scene classifier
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
uv run wta identify screenshot.png         # likely show (faces + scene) + top-5 actors per face + annotated image in data/outputs/
uv run wta identify screenshot.png --no-scene             # show from the faces only (no scene classifier)
uv run wta identify screenshot.png --no-shows             # faces only (no show inference / re-ranking)
uv run wta identify screenshot.png --show "The Bear"      # restrict to one cast (upper bound)
uv run wta label                           # test-set labeling tool -> http://127.0.0.1:8770
uv run wta scene-data                      # scene-classifier frames from TMDb (200 shows + 30 unseen; resumable)
uv run wta scene-train                     # train + evaluate + export data/scene/model/model.onnx (train extra)
uv run wta scene screenshot.png            # top-5 shows from the whole frame (ONNX; no torch needed)
uv run wta show-eval                       # faces vs scene vs both on held-out frames; tunes SCENE_ALPHA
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
| `src/wta/shows.py` | show inference from all faces' candidates + shared credits + the scene classifier; cast re-ranking |
| `src/wta/show_eval.py` | `wta show-eval`: faces / scene / both on held-out frames, picks the scene weight |
| `src/wta/scene/` | scene → show classifier: TMDb dataset (`data.py`), training (`train.py`), ONNX inference (`infer.py`) |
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
- [x] 3. Scene → show classifier (`wta scene-data`, `scene-train`, `scene`). Data: 200 most-voted
      English live-action shows (+30 next-ranked held out as "unseen"), up to 60 episodes × 4 TMDb
      stills + 80 text-free backdrops each: 33,089 frames; split by episode (70/15/15) so no episode
      is on both sides, near-duplicate test frames dropped (dHash). Faces are greyed out in training
      and inference so the classifier uses sets, lighting, grading and costumes, and stays separate
      evidence from the face matcher. Fine-tuned end to end, CutMix/MixUp, temperature-calibrated
      on val, exported to ONNX (inference needs no torch: 19 ms/frame GPU, 110 ms CPU).
      Test set (3,428 frames, 200 shows; chance 0.5%):

      | backbone (torchvision) | top-1 | top-5 | per-show top-1 | ≥50% confident (acc) | unseen ≥50% |
      |---|---|---|---|---|---|
      | ConvNeXt-T, ImageNet | 31.0% | 50.0% | 28.7% | 16% (79%) | 3.6% |
      | + stochastic depth, CutMix/MixUp, wider crops | 32.4% | 54.2% | 30.0% | 18% (81%) | 4.1% |
      | **RegNetY-16GF, SWAG→ImageNet** (default) | **46.3%** | **68.3%** | **43.8%** | 37% (79%) | 9.2% |

      Pretraining data mattered far more than regularization. The most confused pairs are shows
      that share sets, crews or a look: True Blood→Vampire Diaries, Better Call Saul→Breaking Bad,
      The Originals→Vampire Diaries/Legacies, Flash→Supergirl. On shows it never saw, the top
      probability is lower (0.26 vs 0.45; AUROC 0.70) but 9% still get a ≥50% guess, so step 5
      must mix its output with the face evidence rather than trust it outright. Not done yet:
      the face-masking ablation (`--no-mask`) and accuracy on real screenshots (test set).
- [x] 4. Show inference from multiple faces (`shows.py`; model in its docstring). Each face's
      match scores become a distribution over actors; each title is scored by how well its cast
      (weighted by episode share) explains every face at once, then each face is re-ranked by
      averaging over titles. Self/voice credits and unreleased titles are ignored. On 144 TMDb
      episode stills from 12 shows (6 not in the gallery's seed casts), with 2+ faces the right
      show is top-1 in 50/62 and top-3 in 57/62; guesses at ≥50% are right 30/31 (the miss:
      Big Bang Theory → Roseanne, where both recognized actors starred in both). One face alone
      is never confident (correct: actors have dozens of credits). Parameters are untuned
      (temperature, out score, ρ, prior); tune on the test set.
- [x] 5. Combine scene + multi-face evidence, re-rank by cast (`shows.py`, `wta show-eval`; model in
      the `shows.py` docstring). The classifier's calibrated P(show) becomes a likelihood ratio
      p_s / q_s (q_s: how often the show was in its training data, 16–247 frames) mixed with 1 at
      weight α, so a confident wrong scene can't veto the faces. Titles it wasn't trained on are left
      neutral, and its 200 shows join the title list even with no gallery actor in them. Each face is
      re-ranked by the other faces and the scene, not its own match (which counted it twice), so a
      single face is now re-ranked too. Optional show name: `--show`. α = 0.9 was picked on val frames
      plus 15 of the unseen shows; reported on the test frames (3,428, 200 shows) and the other 15
      unseen shows (370 frames). Right show ranked first:

      | | faces only | scene only | **both** |
      |---|---|---|---|
      | test, all frames | 35.5% | 35.9% | **61.0%** |
      | test, 1 face (1,330) | 23.0% | 30.5% | **54.6%** |
      | test, 2+ faces (1,994) | 45.6% | 40.1% | **67.1%** |
      | unseen shows | 18.6% | 0% | **18.9%** |

      Guesses at ≥50%: on test, 37% of frames (right 98.0%) vs 17% with faces only (right 93.6%). On
      unseen shows the scene adds a few confident mistakes (2.7% of frames vs 1.6%). The scene alone
      (35.9%) is below the classifier's own top-1 (46.4%) because it can't rule out the 68,790 titles
      it wasn't trained on, and popular ones outrank it when no face helps. Caveats: these are TMDb
      stills, the classifier's own domain, so re-check α on real screenshots. The probabilities are
      conservative: P_OTHER and the title prior are untuned (a Bear still with an unrecognized face:
      scene 92% → The Bear ranked first but at 10%). Calibrate them on the test set.
- [ ] 6. Web app (React/Vite + FastAPI, Hugging Face Spaces)
- [ ] 7. (optional) Fine-tune ArcFace on TV-style faces
- [ ] Evaluation + failure analysis
