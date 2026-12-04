"""The web app (proposal step 6): `wta serve`, or the Docker image for Hugging Face Spaces.

    server.py         FastAPI app: the models (Pipeline), the JSON API and the static page
    static/index.html the single-page front end (plain HTML + JavaScript, no build step)
    bundle.py         `wta bundle`: the app plus the data it needs, as a folder for a Docker Space
"""
