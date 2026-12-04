---
title: Who's That Actor?
emoji: 🎬
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Name every actor in a TV or movie screenshot
---

# Who's That Actor?

Paste a TV or movie screenshot. Every face gets its five most likely actors (from a gallery of
~2,900 actors built from TMDb profile photos) and their filmography, and the show is guessed from
all the faces together plus a scene classifier that knows the look of 200 TV shows.

CAP 5415 course project. Code: https://github.com/ryanc0804/whos-that-actor

- Faces: InsightFace `buffalo_l` (SCRFD detection + ArcFace embeddings), licensed for
  non-commercial research use only.
- Scene classifier: RegNetY-16GF (SWAG pretraining) fine-tuned on TMDb episode stills, run with
  ONNX Runtime.
- Data: this product uses the TMDB API but is not endorsed or certified by TMDB.

Uploaded screenshots are processed in memory and not stored.
