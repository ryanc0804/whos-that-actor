"""Who's That Actor? (wta): identify the actors, and the show or movie, in TV/movie screenshots.

Pipeline (one module per stage):

  faces.py    detect faces and compute ArcFace embeddings (pretrained InsightFace models)
  gallery.py  build the actor gallery from TMDb: one template embedding per actor
  match.py    cosine similarity of each face against the gallery, top-k, "unknown" threshold
  scene/      classifier that recognizes the show from the background (faces greyed out)
  shows.py    Bayesian combination of face matches and scene evidence: infer the title, re-rank faces
  tmdb.py     TMDb API client used to build the gallery and the scene dataset
  evaluate.py, show_eval.py   evaluation of the face matcher and of show inference
  cli.py      `uv run wta <command>` entry point; app/ is the web app, labeler/ the test-set tool
"""
