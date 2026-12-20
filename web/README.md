# web/ (MIT-908 spike, see docs/decisions/0013-browser-play.md)

Build and serve locally (port 8000). `orbital_gym` and the pure-Python deps are copied
into the app folder at build time and are not committed:

    uv venv .venv-web && uv pip install --python .venv-web/bin/python pygbag gymnasium
    web/build.sh        # stage a copy under web/.stage/spike, then pygbag serves it
