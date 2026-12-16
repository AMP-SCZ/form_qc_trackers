#!/bin/bash
# Start the FormQC dashboard (review server) on the VM.
#
# Code and Python environment: this folder (the GitHub clone).
# Data (dashboard HTML, comments, login): FORMQC_DATA_DIR, kept OUTSIDE
# the clone so participant data and passwords never end up in Git.
#
# Used by the system service; can also be run by hand for testing.

set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${FORMQC_DATA_DIR:-/opt/formqc-dashboard}"

export FORMQC_BASE_PATH="${FORMQC_BASE_PATH:-/formqc}"
export FORMQC_PORTAL_HTML="${FORMQC_PORTAL_HTML:-$DATA_DIR/formqc_portal.html}"
export FORMQC_REVIEW_DIR="${FORMQC_REVIEW_DIR:-$DATA_DIR/review_data}"
export FORMQC_REVIEW_LOGIN_FILE="${FORMQC_REVIEW_LOGIN_FILE:-$DATA_DIR/qc_review_login.txt}"
export FORMQC_REVIEW_HOST="${FORMQC_REVIEW_HOST:-127.0.0.1}"
export FORMQC_REVIEW_PORT="${FORMQC_REVIEW_PORT:-8444}"

# New files (backups, comments) readable/writable by the group only.
umask 0007

cd "$APP_DIR"
exec "$APP_DIR/venv/bin/python" main/analyze_flags/qc_dashboard/review_server.py