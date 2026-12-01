#!/usr/bin/env bash
# Launcher for Click-to-Track.
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# ROS setup scripts commonly export a workspace-wide PYTHONPATH.  This app has
# no ROS dependency, and mixing those Python 3.12 packages into its Python 3.13
# virtual environment can cause misleading dependency errors or import crashes.
unset PYTHONPATH
exec "$DIR/.venv/bin/python" "$DIR/app.py" "$@"
