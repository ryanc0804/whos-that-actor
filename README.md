# Who's That Actor?

CAP 5415 term project. Paste a TV/movie screenshot and, for each face, get the most likely actors
and what else they've been in, plus the show or movie the frame most likely comes from.
The report is `report/main.tex` (PDF: `5569066-CannonRyan-Project.pdf`).

## Quick start

```bash
uv sync                                    # Python 3.12 + all inference dependencies
# unzip wta-data.zip here (see "Data and trained models"), then:
uv run wta serve                           # web app -> http://127.0.0.1:8780
uv run wta identify screenshot.png         # same pipeline on the command line
uv run pytest                              # unit tests (no data needed)
```

## Requirements

- **Python 3.12** and **[uv](https://docs.astral.sh/uv/)**, which installs everything else at the exact
  versions in `uv.lock`.
- **Libraries** (declared in `pyproject.toml`):
  - inference: `insightface` (SCRFD face detection, ArcFace embeddings), `onnxruntime-gpu` (runs the
    face models and the scene classifier; falls back to CPU without CUDA), `opencv-python-headless`,
    `numpy`, `tqdm`;
  - TMDb client, used only to build the data: `requests`, `python-dotenv`;
  - web app: `fastapi`, `uvicorn`, `python-multipart`;
  - training the scene classifier (`train` extra): `torch`, `torchvision`, `onnxscript`;
  - tests: `pytest`, `httpx`; figures for the report: `matplotlib`.
- **Hardware:** a CPU is enough to run the app and `wta identify`. Training the scene classifier needs
  an NVIDIA GPU (trained on an RTX 5060 Ti, 16 GB: about 47 minutes for the final model).
- **TMDb API token** (free): only to rebuild the data, not to run the app with the prebuilt files.

## Data and trained models

Datasets are not included: they are TMDb images, and the code downloads and rebuilds them. To run the
system without rebuilding, download the prebuilt files, `wta-data.zip` (about 360 MB, from the link given
with the submission), and unzip it in the repository root:

```
data/gallery/gallery.npz        2,867 actor templates + photo embeddings (27 MB)
data/gallery/people.json        their names, TMDb photos and credits (30 MB)
data/scene/model/model.onnx     scene -> show classifier, RegNetY-16GF (325 MB)
data/scene/model/classes.json   its 200 shows, softmax temperature and preprocessing
```

To rebuild everything from TMDb instead (token in `.env`; times on a desktop with an RTX 5060 Ti):

```bash
uv run wta gallery --popular 2000 --tv 50       # actor gallery (~75 min on a laptop CPU)
uv run wta scene-data                            # 33,089 stills/backdrops of 230 shows, split by episode
uv sync --extra gpu --extra train
uv run wta scene-train --arch regnet_y_16gf --epochs 10 --batch 16 --lr 5e-5 --mix 0.5 --min-scale 0.3
uv run wta show-eval && uv run wta show-eval --tune-prior   # show inference: tunes the scene weight and prior
uv run wta eval                                  # face matching: held-out photos + TV stills, failure sheets
uv run --with matplotlib python report/make_figures.py      # report figures
```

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
uv run wta show-eval --tune-prior          # tunes PRIOR_POWER and P_OTHER at that SCENE_ALPHA
uv run wta eval                            # face-matcher evaluation + failure sheets in data/eval/
uv run wta serve                           # the web app -> http://127.0.0.1:8780
uv run wta bundle                          # app + gallery + scene model -> build/space/ (Hugging Face Space)
uv run pytest
```

## Web app

`uv run wta serve`, then open http://127.0.0.1:8780. Paste (`Ctrl+V`), drop or choose a screenshot,
or click one of the example TMDb stills. Each face gets a box and its top 5 actors (with TMDb photos);
the likely show is listed with the faces that support it, and clicking an actor shows their
filmography (from the gallery's TMDb credits, the likely show highlighted). Two switches turn off
the show context and the scene classifier. If you know the show, type it in the box at the top and
pick it from the list: it gets 99% of the title prior (`shows.hinted_prior`), so it settles ambiguous
frames and re-ranks even a single face toward its cast, while faces that clearly share a different
title still overrule it. On the test stills (2,867 actors), naming the true show raises credited top
matches from 41.1% (inferred show) to 43.5% and the precision of named faces from 96.0% to 98.1%
(report, "Naming the show"). Everything runs in one FastAPI process with a single
static page (`src/wta/app/`): no TMDb key is needed at runtime, and nothing uploaded is stored.
About 0.7 s per screenshot on the RTX 5060 Ti, a few seconds on a CPU.

Deploying to Hugging Face Spaces (Docker; free CPU hardware is enough):

```bash
uv run wta bundle                          # -> build/space/ (~380 MB: code, gallery, scene model, Dockerfile)
docker build -t wta build/space && docker run -p 7860:7860 wta    # optional local test
uvx --from huggingface_hub hf auth login
uvx --from huggingface_hub hf repo create <user>/whos-that-actor --repo-type space --space-sdk docker
uvx --from huggingface_hub hf upload <user>/whos-that-actor build/space . --repo-type space
```

The image bakes in the InsightFace models, so the Space starts in ~15 s without downloading
anything.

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
| `src/wta/show_eval.py` | `wta show-eval`: faces / scene / both on held-out frames, picks the scene weight and title prior |
| `src/wta/evaluate.py` | `wta eval`: face matcher on held-out photos, TMDb stills (credit consistency), the labeled test set |
| `src/wta/app/` | web app (FastAPI + one static page) and `wta bundle` for Hugging Face Spaces |
| `deploy/` | Space Dockerfile and Space card |
| `report/` | course report (`main.tex` + `references.bib`, course template layout) + `make_figures.py` (`uv run --with matplotlib python report/make_figures.py`) |
| `tests/` | unit tests: matching, show inference, scene preprocessing, web app routes (`uv run pytest`) |
| `src/wta/scene/` | scene → show classifier: TMDb dataset (`data.py`), training (`train.py`), ONNX inference (`infer.py`) |
| `src/wta/labeler/` | test-set labeling tool (FastAPI + one static page) |
| `src/wta/cli.py` | `wta` command |
| `data/` (gitignored) | TMDb cache, photos, embeddings, gallery |

## Progress vs. proposal

- [x] 1. Face detection + embeddings (pretrained InsightFace)
- [x] 2. Actor matching: gallery templates, top-k, unknown threshold (0.30, tuned by `wta eval`, see below).
      Current gallery: 2,867 actors / 10,683 photos (`--popular 2000 --tv 50`, ~75 min on a
      laptop CPU). TMDb photos are clean: the median photo-to-rest similarity is 0.78, and only
      3 photos were dropped as a different person. On the No Way Home cast poster, 11/12 faces
      are named correctly. The miss is a 27 px face (probably Jamie Foxx, who isn't in the gallery)
      and is correctly flagged unknown.
      Gallery-size ablation (report, "Gallery coverage"): `--popular 2000 --tv 250` gives 6,138
      actors / 18,361 photos and covers the top-10 cast of all 200 scene-dataset shows (47% before).
      On TV stills at the same 0.30 threshold, faces accepted rise from 36.8% to 60.1% and
      precision from 94.7% to 97.5%. The report's other results and `wta-data.zip` use the
      2,867-actor gallery.
- [ ] Hand-labeled screenshot test set: ~200–300 faces from 10–15 shows. The labeling tool and its
      evaluation (`wta eval testset`: top-1/top-5 with and without show context, unknown rejection,
      accuracy per difficulty tag) are done; the labels aren't. Until then the two automatic test
      sets below stand in for it.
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
      | **RegNetY-16GF, SWAG** (ImageNet linear head) (default) | **46.3%** | **68.3%** | **43.8%** | 37% (79%) | 9.2% |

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
      is never confident (correct: actors have dozens of credits). The temperature, out score and ρ
      are still first guesses (the title prior is tuned in step 5); tune them on the labeled test set.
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

      Guesses at ≥50%: on test, 42% of frames (right 96.8%) vs 22% with faces only (right 87.8%). On
      unseen shows the scene adds a few confident mistakes (4.3% of frames vs 3.0%). The scene alone
      (35.9%) is below the classifier's own top-1 (46.4%) because it can't rule out the 68,790 titles
      it wasn't trained on, and popular ones outrank it when no face helps.

      Title prior (`wta show-eval --tune-prior`, same protocol): PRIOR_POWER = 1 is best of 0.5–3.
      P_OTHER (prior of "none of these titles") can't be tuned here: every evaluation frame is from a
      title in the index, so the log-likelihood keeps improving as it falls (0.5: −4.82, 0.1: −4.33,
      0.02: −4.25). It is set to 0.1 instead of the first guess 0.5, which makes guesses less
      timid (test: 42% of frames at ≥50%, up from 37%) at the cost of more confident mistakes on
      unseen shows (4.3% vs 2.7% of frames); top-1 doesn't change. Caveats: these are TMDb stills,
      the classifier's own domain, so re-check α and P_OTHER on real screenshots. Probabilities stay
      conservative when the faces don't help (a Bear still with an unrecognized face: scene 93% →
      The Bear ranked first, at 17%).
- [x] 6. Web app: FastAPI + one static page instead of React/Vite (one process, no Node build;
      see [Web app](#web-app)), packaged for Hugging Face Spaces with Docker (`wta bundle`, `deploy/`).
      The image builds and runs locally (CPU only, ~0.5 s per screenshot); uploading it to a Space
      needs your Hugging Face account.
- [ ] 7. (optional) Fine-tune ArcFace on TV-style faces: not done. The evaluation below suggests
      the bigger wins are elsewhere (small and blurred faces fall below the threshold before they're
      misranked).
- [x] Evaluation + failure analysis on two automatic test sets (`wta eval`, see
      [Evaluation](#evaluation)); the hand-labeled set is still to come.

## Evaluation

`uv run wta eval` (details in the `evaluate.py` docstring; results in `data/eval/eval.json`, failure
sheets `data/eval/failures_*.jpg`). Hand labels take hours, so two test sets are built from TMDb.

**Held-out photos** (exact labels): 771 gallery actors, each with a TMDb profile photo that wasn't used
for their template (29 copies of template photos dropped), and 500 cast members of the scene dataset's
shows who aren't in the gallery. Top-1 and top-5 are 100%: same-domain portraits are easy (right
matches average 0.76 cosine, the best match of someone not in the gallery 0.24). The threshold 0.30
lets through 5% of the outsiders (0.335 for 1%) while accepting 99.7% of the insiders. Degrading the
aligned face one problem at a time shows what screenshots cost:

| degradation | mild | | strong | | strongest | |
|---|---|---|---|---|---|---|
| | top-1 | accepted & right | top-1 | accepted & right | top-1 | accepted & right |
| resolution (face side, px) | 32: 99.4% | 99.0% | 24: 97.8% | 95.5% | 16: 78.1% | 56.8% |
| Gaussian blur (σ at 112 px) | 2: 99.5% | 99.2% | 3: 97.5% | 95.2% | 4: 88.7% | 74.7% |
| JPEG quality | 20: 99.7% | 99.4% | 10: 99.2% | 98.4% | 5: 94.3% | 87.8% |
| darkness (×0.2 / 0.1 + noise) | 0.2: 99.9% | 99.6% | 0.1: 99.4% | 99.2% | | |

Resolution and blur matter, darkness hardly does, and the right actor usually stays in the top 5
(88% at 16 px) after it has fallen below the threshold.

**TMDb episode stills** (val / test / unseen frames of the scene dataset, 448 px wide; 7,267 test
faces): the faces aren't labeled, but each episode's credits are known. A match to someone credited in
that episode is almost surely right (a random wrong match lands there 0.2% of the time), so that rate
estimates precision. It errs low when the right actor is uncredited (extras, missing guest credits).

| threshold | test precision | test faces accepted | unseen shows precision |
|---|---|---|---|
| none (top-1 of every face) | 37.9% | 100% | 25.7% |
| 0.285 (90% on val) | 91.0% | 38.9% | 83.1% |
| **0.30 (app default)** | 94.7% | 36.8% | 89.6% |
| 0.305 (95% on val) | 95.5% | 36.3% | 92.8% |
| 0.34 | 98.8% | 33.4% | 97.7% |

Only 38% of faces have a credited top match at all: many are extras, background faces or actors outside
the gallery, which is what the threshold is for. Failure analysis (test faces, at 0.285, the
threshold with 90% precision on val):

- **Size** is the main factor. Accepted: 10% of faces under 20 px, 42% at 28–40 px, 58% at 80+ px;
  precision of what's accepted stays 87–93% at every size, so the threshold adapts.
- **Blur** (Laplacian variance, quartiles): 14% accepted in the blurriest quarter vs 53% in the
  sharpest. **Brightness**: 30% in the darkest quarter vs 44% in the brightest.
- **Pose** (nose offset from the landmarks) matters less than expected: 40% accepted when frontal,
  34% near profile, same precision.
- **Confident errors** (accepted, not credited; sheet in `data/eval/failures_frames.jpg`) sit just
  above the threshold (most at 0.29–0.35), are mostly small, side-on, dark or blurred, and go to a
  same-looking actor; some are probably right but uncredited. No "hub" actor attracts them: the ten
  most frequent wrong matches account for 9% of confident errors, with at most 4 each.
- **Show context** (faces + scene re-ranking, the app's default) raises the credited top-1 rate from
  37.9% to 40.9%, most for faces under 20 px (12.9% → 18.6%). This is an upper bound: re-ranking
  favors the show's cast, so a wrong co-star counts as right.
