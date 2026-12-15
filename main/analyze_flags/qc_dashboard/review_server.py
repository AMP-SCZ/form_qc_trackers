"""FormQC review server: saves site comments and network decisions.

What it does
------------
1. Shows the dashboard (formqc_portal.html) in the browser.
2. Saves site explanations ("comments") for individual QC flags.
3. Saves network QC comments for individual QC flags.
4. Saves network QC decisions ("Manually resolved" checkbox).
5. Keeps a history of every action, so nothing is ever lost.

Where the data is kept
----------------------
Two plain files in one folder (default: /data/predict1/formqc/review_data):

    reviews.json         the current comment and status of each flag
    review_history.csv   one line per action (who, what, when);
                         lines are only ever added, never changed
    backups/             a copy of reviews.json each time the server starts

Why plain files instead of a database: the shared /data drive does not
support the file locks a database like SQLite needs. Instead, this
server is the ONLY program that writes these files, and it saves one
change at a time. Each save goes to a temporary file first and is then
swapped in, so a crash can never leave a half-written file.

Two rules:
  * Run only ONE copy of this server at a time (it checks this itself).
  * Do not edit reviews.json by hand while the server is running.
    Reading or copying the files is always fine.

How to run (from the folder that contains "analyze_flags")
-----------------------------------------------------------
    python -m analyze_flags.qc_dashboard.review_server

Then open http://localhost:8000 (through an SSH tunnel / VS Code port
forwarding if the server is remote).

Settings (optional environment variables)
-----------------------------------------
    FORMQC_PORTAL_HTML   path to formqc_portal.html
                         (default: next to this file)
    FORMQC_REVIEW_DIR    folder for the review files
                         (default: /data/predict1/formqc/review_data)
    FORMQC_REVIEW_PORT   port number (default: 8000)

    FORMQC_REVIEW_HOST   127.0.0.1 (default): only this machine / SSH tunnels
                         0.0.0.0: anyone on the network with the link
                         (refuses to start without a password file)
    FORMQC_REVIEW_LOGIN_FILE
                         shared login, one line "username:password"
                         (default: <dependencies_path>/qc_review_login.txt,
                         the same folder as qc_db_uri.txt)

SECURITY: by default the server only listens on this machine
(127.0.0.1). Opening it to the network (FORMQC_REVIEW_HOST=0.0.0.0)
requires the shared login file, and uses plain HTTP: fine for a
short internal demo on the MGB network/VPN, but not for long-term use
or for external sites (that needs HTTPS and individual logins).
"""

import atexit
import base64
import csv
import hmac
import json
import os
import re
import shutil
import socket
import threading
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field


# ==============================================
# SETTINGS
# ==============================================

HERE = Path(__file__).resolve().parent

PORTAL_HTML = Path(
    os.environ.get("FORMQC_PORTAL_HTML", HERE / "formqc_portal.html")
)
DATA_DIR = Path(
    os.environ.get("FORMQC_REVIEW_DIR", "/data/predict1/formqc/review_data")
)
PORT = int(os.environ.get("FORMQC_REVIEW_PORT", "8000"))

# Who can reach the server:
#   127.0.0.1 (default) = only this machine (you, or SSH tunnels)
#   0.0.0.0             = anyone on the network who has the link
#                         (only allowed with a password file, below)
HOST = os.environ.get("FORMQC_REVIEW_HOST", "127.0.0.1")

REVIEWS_FILE = DATA_DIR / "reviews.json"
HISTORY_FILE = DATA_DIR / "review_history.csv"
BACKUP_DIR = DATA_DIR / "backups"
LOCK_FILE = DATA_DIR / "server.lock"

def dependencies_folder():
    """The pipeline's dependencies folder (paths.dependencies_path in
    config.json), the same place qc_db_uri.txt is kept."""
    if len(HERE.parents) < 3:          # not inside the project (e.g. on the VM)
        return None
    project_root = HERE.parents[2]          # folder with config.json
    try:
        with open(project_root / "config.json", encoding="utf-8") as f:
            folder = json.load(f)["paths"]["dependencies_path"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    folder = Path(folder)
    return folder if folder.is_absolute() else project_root / folder


# Shared login for the page: one line "username:password". When this
# file exists, the browser asks for the username and password before
# showing anything.
_deps = dependencies_folder()
LOGIN_FILE = Path(
    os.environ.get(
        "FORMQC_REVIEW_LOGIN_FILE",
        (_deps / "qc_review_login.txt") if _deps
        else (DATA_DIR / "qc_review_login.txt"),
    )
)

KEEP_BACKUPS = 30   # how many start-up backups of reviews.json to keep

# A flag ID is exactly 24 lowercase letters/numbers (see flag_key in
# participant_qc_tab.py). Anything else is rejected.
FLAG_ID_PATTERN = re.compile(r"^[0-9a-f]{24}$")

# Details stored with each flag, so people can read the files and so
# comments can later be copied into the Excel trackers.
DETAIL_FIELDS = (
    "network", "site", "participant", "timepoint",
    "form", "variable", "message",
)

# Fields sent back to the web page for each flag.
PUBLIC_FIELDS = (
    "site_comment", "comment_by", "comment_at",
    "network_comment", "network_comment_by", "network_comment_at",
    "resolved", "resolved_by", "resolved_at", "decision_at",
)

HISTORY_COLUMNS = (
    "done_at", "action", "value", "done_by", "flag_key",
) + DETAIL_FIELDS


def now():
    """Current time in UTC, as text (for example 2026-11-19T18:25:07+00:00)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ==============================================
# ONLY ONE SERVER AT A TIME
# ==============================================

def process_is_running(pid):
    """True if a process with this number is running on this machine."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True   # it exists, it just belongs to another user
    return True


def claim_lock():
    """Create server.lock so a second copy of the server refuses to start.

    If an old lock is left behind by a server that crashed on this same
    machine, it is detected and replaced automatically.
    """
    me = {
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "started_at": now(),
    }

    for _attempt in range(2):
        try:
            # O_EXCL: create the file only if it does not exist yet.
            handle = os.open(
                LOCK_FILE, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644
            )
        except FileExistsError:
            try:
                other = json.loads(LOCK_FILE.read_text())
            except (OSError, ValueError):
                other = {}

            same_machine = other.get("host") == me["host"]
            other_pid = other.get("pid")

            if (same_machine and isinstance(other_pid, int)
                    and not process_is_running(other_pid)):
                # Left over from a server that stopped unexpectedly.
                LOCK_FILE.unlink(missing_ok=True)
                continue

            raise SystemExit(
                "Another copy of the review server seems to be running "
                f"(host {other.get('host', '?')}, process "
                f"{other.get('pid', '?')}, started "
                f"{other.get('started_at', '?')}).\n"
                "Stop that one first. If you are sure it is not running, "
                f"delete this file and try again:\n  {LOCK_FILE}"
            )

        with os.fdopen(handle, "w") as lock:
            json.dump(me, lock)

        def release():
            try:
                if json.loads(LOCK_FILE.read_text()).get("pid") == me["pid"]:
                    LOCK_FILE.unlink()
            except (OSError, ValueError):
                pass

        atexit.register(release)
        return

    raise SystemExit(f"Could not create {LOCK_FILE}.")


# ==============================================
# STORAGE
# ==============================================

class ReviewStore:
    """Keeps all reviews in memory and saves them to plain files.

    Reading is instant (from memory). Every change is saved to disk
    before the web page is told it worked. One change at a time.
    """

    def __init__(self):
        self._lock = threading.Lock()   # "one change at a time"
        self._reviews = {}

    # ---------- start-up ----------

    def load(self):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        BACKUP_DIR.mkdir(exist_ok=True)

        if REVIEWS_FILE.exists():
            try:
                content = json.loads(REVIEWS_FILE.read_text(encoding="utf-8"))
                self._reviews = content["reviews"]
            except (ValueError, KeyError, TypeError) as error:
                # Never overwrite a file we cannot read.
                raise SystemExit(
                    f"Cannot read {REVIEWS_FILE} ({error}).\n"
                    f"Restore it from {BACKUP_DIR} before starting."
                )
            self._backup()

        if not HISTORY_FILE.exists():
            with open(HISTORY_FILE, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(HISTORY_COLUMNS)

    def _backup(self):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        shutil.copy2(REVIEWS_FILE, BACKUP_DIR / f"reviews_{stamp}.json")
        old = sorted(BACKUP_DIR.glob("reviews_*.json"))[:-KEEP_BACKUPS]
        for path in old:
            path.unlink(missing_ok=True)

    # ---------- saving ----------

    def _save_reviews(self):
        """Write reviews.json safely: temporary file first, then swap."""
        temporary = REVIEWS_FILE.with_name(
            f".reviews.{os.getpid()}.tmp"
        )
        with open(temporary, "w", encoding="utf-8") as f:
            json.dump(
                {"saved_at": now(), "reviews": self._reviews},
                f, ensure_ascii=False, separators=(",", ":"),
            )
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, REVIEWS_FILE)   # swap in all at once

    def _add_history(self, record, flag_key, action, value, done_by, done_at):
        with open(HISTORY_FILE, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [done_at, action, value, done_by, flag_key]
                + [record.get(field, "") for field in DETAIL_FIELDS]
            )
            f.flush()
            os.fsync(f.fileno())

    # ---------- reading ----------

    @staticmethod
    def _public(record):
        return {
            "site_comment": record.get("site_comment", ""),
            "comment_by": record.get("comment_by", ""),
            "comment_at": record.get("comment_at", ""),
            "network_comment": record.get("network_comment", ""),
            "network_comment_by": record.get("network_comment_by", ""),
            "network_comment_at": record.get("network_comment_at", ""),
            "resolved": bool(record.get("resolved", False)),
            "resolved_by": record.get("resolved_by", ""),
            "resolved_at": record.get("resolved_at", ""),
            # When "Manually resolved" was last ticked or unticked on the
            # website. The page needs it to know the website's decision
            # overrides the tracker's "Y".
            "decision_at": record.get("decision_at", ""),
        }

    def get(self, flag_key):
        """A copy of one flag's saved record (or None)."""
        with self._lock:
            record = self._reviews.get(flag_key)
            return dict(record) if record else None

    def all_public(self):
        with self._lock:
            return {
                key: self._public(record)
                for key, record in self._reviews.items()
            }

    # ---------- changing ----------

    def change(self, flag_key, details, updates, action, value, done_by):
        """Apply one change to one flag, save it, and record it in history.

        If saving fails, the change is undone in memory too, so memory
        and files always agree.
        """
        with self._lock:
            previous = self._reviews.get(flag_key)
            record = dict(previous) if previous else {}

            for field in DETAIL_FIELDS:
                value_from_page = getattr(details, field, "")
                if value_from_page:
                    record[field] = value_from_page

            record.update(updates)
            record["updated_at"] = updates.get("updated_at") or now()

            self._reviews[flag_key] = record
            try:
                self._save_reviews()
            except Exception:
                if previous is None:
                    self._reviews.pop(flag_key, None)
                else:
                    self._reviews[flag_key] = previous
                raise

            self._add_history(
                record, flag_key, action, value, done_by,
                record["updated_at"],
            )
            return self._public(record)


# ==============================================
# WHAT THE WEB PAGE SENDS
# ==============================================

class FlagDetails(BaseModel):
    network: str = Field(default="", max_length=20)
    site: str = Field(default="", max_length=200)
    participant: str = Field(default="", max_length=100)
    timepoint: str = Field(default="", max_length=200)
    form: str = Field(default="", max_length=300)
    variable: str = Field(default="", max_length=300)
    message: str = Field(default="", max_length=5000)


class CommentRequest(BaseModel):
    comment: str = Field(min_length=1, max_length=2000)
    name: str = Field(default="", max_length=100)
    details: FlagDetails = FlagDetails()


class DecisionRequest(BaseModel):
    name: str = Field(default="", max_length=100)
    details: FlagDetails = FlagDetails()


def check_flag_key(flag_key):
    if not FLAG_ID_PATTERN.match(flag_key):
        raise HTTPException(status_code=400, detail="Unknown flag ID.")


def save_or_fail(*args):
    try:
        return store.change(*args)
    except OSError as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not save to {DATA_DIR}: {error}",
        )


# ==============================================
# START-UP
# ==============================================

DATA_DIR.mkdir(parents=True, exist_ok=True)
claim_lock()
store = ReviewStore()
store.load()

app = FastAPI(title="FormQC review server")


# ==============================================
# LOGIN (when qc_review_login.txt exists)
# ==============================================

def read_login():
    """(username, password) from the login file, or None if no file.

    The file has one line: username:password
    """
    if not LOGIN_FILE.exists():
        return None
    line = LOGIN_FILE.read_text(encoding="utf-8").strip()
    username, separator, password = line.partition(":")
    if not separator or not username.strip() or not password.strip():
        raise SystemExit(
            f"{LOGIN_FILE} must contain one line: username:password"
        )
    return username.strip(), password.strip()


LOGIN = read_login()

if HOST != "127.0.0.1" and LOGIN is None:
    raise SystemExit(
        f"Refusing to open the server to the network ({HOST}) without a "
        f"login.\nCreate {LOGIN_FILE} containing one line: "
        "username:password"
    )


def same(given, expected):
    """Compare two texts safely (takes the same time either way)."""
    return hmac.compare_digest(given.encode("utf-8"), expected.encode("utf-8"))


@app.middleware("http")
async def require_login(request: Request, call_next):
    """Ask for the username and password before showing anything.

    The browser shows a small login box, and remembers the login for the
    rest of the session.
    """
    if LOGIN is None:
        return await call_next(request)

    header = request.headers.get("authorization", "")
    if header.lower().startswith("basic "):
        try:
            decoded = base64.b64decode(header[6:]).decode("utf-8")
            username, _, password = decoded.partition(":")
            if same(username, LOGIN[0]) and same(password, LOGIN[1]):
                return await call_next(request)
        except (ValueError, UnicodeDecodeError):
            pass

    return Response(
        "Login required.",
        status_code=401,
        headers={"WWW-Authenticate": 'Basic realm="FormQC review"'},
    )


def reviewer(request, typed_name):
    """The name saved with an action: whatever is in the "Your name" box
    (everyone shares one login, so the login name says nothing)."""
    return typed_name.strip()

NO_CACHE = {"Cache-Control": "no-store"}


# ==============================================
# WEB ADDRESSES
# ==============================================

@app.get("/")
def show_dashboard():
    """Show the latest dashboard page."""
    if not PORTAL_HTML.exists():
        raise HTTPException(
            status_code=404,
            detail=(
                f"Dashboard not found at {PORTAL_HTML}. "
                "Run run_qc_portal first."
            ),
        )
    return FileResponse(PORTAL_HTML, headers=NO_CACHE)


@app.get("/api/reviews")
def all_reviews():
    """All saved comments and decisions, used when the page loads."""
    return {"reviews": store.all_public()}


@app.post("/api/reviews/{flag_key}/comment")
def save_comment(flag_key: str, request: CommentRequest, http: Request):
    """A site saves (or updates) its explanation for one flag."""
    check_flag_key(flag_key)
    comment = request.comment.strip()
    if not comment:
        raise HTTPException(status_code=400, detail="Comment is empty.")

    name = reviewer(http, request.name)
    timestamp = now()
    return save_or_fail(
        flag_key, request.details,
        {
            "site_comment": comment,
            "comment_by": name,
            "comment_at": timestamp,
            "updated_at": timestamp,
        },
        "site_comment", comment, name,
    )


@app.post("/api/reviews/{flag_key}/network_comment")
def save_network_comment(flag_key: str, request: CommentRequest, http: Request):
    """Network QC saves (or updates) its comment for one flag."""
    check_flag_key(flag_key)
    comment = request.comment.strip()
    if not comment:
        raise HTTPException(status_code=400, detail="Comment is empty.")

    name = reviewer(http, request.name)
    timestamp = now()
    return save_or_fail(
        flag_key, request.details,
        {
            "network_comment": comment,
            "network_comment_by": name,
            "network_comment_at": timestamp,
            "updated_at": timestamp,
        },
        "network_comment", comment, name,
    )


@app.post("/api/reviews/{flag_key}/resolve")
def mark_ok(flag_key: str, request: DecisionRequest, http: Request):
    """Network QC ticks "Manually resolved" for one flag."""
    check_flag_key(flag_key)
    name = reviewer(http, request.name)
    timestamp = now()
    return save_or_fail(
        flag_key, request.details,
        {
            "resolved": True,
            "resolved_by": name,
            "resolved_at": timestamp,
            "decision_at": timestamp,   # when ticked/unticked (used by the Excel sync)
            "updated_at": timestamp,
        },
        "resolved", "yes", name,
    )


@app.post("/api/reviews/{flag_key}/unresolve")
def undo_mark_ok(flag_key: str, request: DecisionRequest, http: Request):
    """Network QC unticks "Manually resolved" (outstanding again)."""
    check_flag_key(flag_key)
    name = reviewer(http, request.name)
    timestamp = now()
    return save_or_fail(
        flag_key, request.details,
        {
            "resolved": False,
            "resolved_by": "",
            "resolved_at": "",
            "decision_at": timestamp,   # when ticked/unticked (used by the Excel sync)
            "updated_at": timestamp,
        },
        "unresolved", "no", name,
    )


@app.post("/api/reviews/{flag_key}/clear")
def clear_flag(flag_key: str, request: DecisionRequest, http: Request):
    """Remove everything saved for one flag (for example, test entries).

    Empties the site explanation and network comment, and unticks
    "Manually resolved". The next run_qc.py then writes these empty
    values into the trackers, on every tab where the flag appears.
    The history file keeps a record that it was cleared.
    """
    check_flag_key(flag_key)
    record = store.get(flag_key)
    if record is None:
        raise HTTPException(status_code=404, detail="Nothing saved for this flag.")

    name = reviewer(http, request.name)
    timestamp = now()
    updates = {"updated_at": timestamp}

    # Only touch what was actually saved, so the Excel sync only
    # empties the columns the website filled in.
    if record.get("site_comment"):
        updates.update(site_comment="", comment_by=name, comment_at=timestamp)
    if record.get("network_comment"):
        updates.update(network_comment="", network_comment_by=name,
                       network_comment_at=timestamp)
    if record.get("resolved"):
        updates.update(resolved=False, resolved_by="", resolved_at="",
                       decision_at=timestamp)

    return save_or_fail(
        flag_key, FlagDetails(), updates, "cleared", "", name,
    )



# ==============================================
# SERVED UNDER A PATH (e.g. https://host/formqc/)
# ==============================================
# If the web server in front passes the path on unchanged, remove it
# here so the app still sees "/" and "/api/...". Set
# FORMQC_BASE_PATH=/formqc to turn this on; empty = off (as on pnl).

BASE_PATH = os.environ.get("FORMQC_BASE_PATH", "").rstrip("/")


class StripBasePath:
    def __init__(self, inner, prefix):
        self.inner = inner
        self.prefix = prefix

    async def __call__(self, scope, receive, send):
        if self.prefix and scope["type"] == "http":
            path = scope.get("path", "")
            if path == self.prefix:
                # "/formqc" -> "/formqc/" so the page's own links work
                await send({"type": "http.response.start", "status": 308,
                            "headers": [(b"location", (self.prefix + "/").encode())]})
                await send({"type": "http.response.body", "body": b""})
                return
            if path.startswith(self.prefix + "/"):
                new_path = path[len(self.prefix):]
                scope = dict(scope, path=new_path,
                             raw_path=new_path.encode(),
                             root_path=scope.get("root_path", "") + self.prefix)
        await self.inner(scope, receive, send)

# ==============================================
# START THE SERVER
# ==============================================

if __name__ == "__main__":
    import uvicorn

    print(f"Dashboard file: {PORTAL_HTML}")
    print(f"Review files:   {DATA_DIR}")
    if HOST == "127.0.0.1":
        print(f"Open http://localhost:{PORT} in your browser "
              "(only reachable from this machine or an SSH tunnel).")
    else:
        print(f"Open http://{socket.getfqdn()}:{PORT} "
              "(reachable on the network; login required).")
    print("Login:          " + (f"ON ({LOGIN_FILE})" if LOGIN else "off"))

    uvicorn.run(StripBasePath(app, BASE_PATH), host=HOST, port=PORT)