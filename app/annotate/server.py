"""Local annotation web app for annotation/annotation_sheet.csv (stdlib only).

Run from the project root:
    .venv\\Scripts\\python.exe -m app.annotate.server            # binds the Tailscale IP
    .venv\\Scripts\\python.exe -m app.annotate.server --host 127.0.0.1

Security: binds a single private address (default: this PC's Tailscale IPv4), so
only devices on the user's tailnet can reach it. Videos are addressed by row
number only - no file paths are accepted from the client.
The page is blind: it never shows popularity, followers or automatic features.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import threading
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHEET = ROOT / "annotation" / "annotation_sheet.csv"
BACKUP_DIR = ROOT / "annotation" / "backup"
PAGE = Path(__file__).with_name("index.html")
GUIDE = Path(__file__).with_name("guide.html")
LOG = ROOT / "logs" / "annotate_server.log"

EDITABLE = ["dang_chinh", "dang_phu", "do_chac_chan", "so_cat_15s_dau", "cat_theo_beat", "ghi_chu"]
TYPES = {"montage", "dance", "talking", "transform", "skit", "asmr", "moment", "lipsync",
         "showcase", "process", "other"}  # showcase/process added 2026-12-02 after the 40-video pilot
REVIEW_PAGE = Path(__file__).with_name("review.html")
REVIEW_QUEUE = ROOT / "annotation" / "review_queue.json"
REVIEW_STATE = ROOT / "annotation" / "review_state.json"
REVIEW_KINDS = {"type", "beat", "cut", "blind", "music", "beatsync"}  # blind = tap times of cut-count round 2 ("x2");
# music = direct yes/no "edited to music" label (H2 moderator, /music page)
MUSIC_PAGE = Path(__file__).with_name("music.html")
# beatsync = does the editing land on the beat? (/beat page, PC only; queue annotation/beat_queue.json)
BEAT_PAGE = Path(__file__).with_name("beat.html")
BEAT_QUEUE = ROOT / "annotation" / "beat_queue.json"
BEATSYNC_VALUES = {"co", "mot_phan", "khong", "khong_danh_gia"}
ALLOWED = {
    "dang_chinh": TYPES | {""},
    "dang_phu": TYPES | {""},
    "do_chac_chan": {"", "1", "2", "3"},
    "cat_theo_beat": {"", "co", "mot_phan", "khong", "na"},
}
CHUNK = 256 * 1024
lock = threading.Lock()


def log(msg: str) -> None:
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")


def read_sheet() -> tuple[list[str], list[dict]]:
    with SHEET.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def write_sheet(fields: list[str], rows: list[dict]) -> None:
    tmp = SHEET.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, SHEET)  # atomic; fails if Excel holds the file open


def validate(update: dict) -> dict:
    clean = {}
    for k, v in update.items():
        if k not in EDITABLE:
            continue
        v = str(v).strip()
        if k in ALLOWED and v not in ALLOWED[k]:
            raise ValueError(f"{k}: giá trị không hợp lệ '{v}'")
        if k == "so_cat_15s_dau" and v and not (v.isdigit() and int(v) <= 200):
            raise ValueError("so_cat_15s_dau phải là số nguyên 0-200")
        if k == "ghi_chu":
            v = v.replace("\r", " ").replace("\n", " ")[:500]
        clean[k] = v
    return clean


def tailscale_ip() -> str | None:
    for exe in ("tailscale", r"C:\Program Files\Tailscale\tailscale.exe"):
        try:
            out = subprocess.run([exe, "ip", "-4"], capture_output=True, text=True, timeout=10)
            ip = out.stdout.strip().splitlines()[0] if out.stdout.strip() else ""
            if ip.startswith("100."):
                return ip
        except (OSError, subprocess.SubprocessError):
            continue
    return None


class Handler(BaseHTTPRequestHandler):
    server_version = "annotate/1.0"
    protocol_version = "HTTP/1.1"  # keep-alive; Safari streams video better

    def log_message(self, fmt, *args):  # quieter: only errors go to the log file
        pass

    def send_json(self, obj, status=HTTPStatus.OK):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html", "/guide", "/review", "/music", "/beat"):
            body = {"/guide": GUIDE, "/review": REVIEW_PAGE, "/music": MUSIC_PAGE,
                    "/beat": BEAT_PAGE}.get(self.path, PAGE).read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/items":
            with lock:
                _, rows = read_sheet()
            items = [{"stt": r["stt"], "pid": r["pid"], "cut": r["kiem_tra_cat"].strip() in ("x", "x2"),
                      "blind": r["kiem_tra_cat"].strip() == "x2",
                      **{k: r.get(k, "") for k in EDITABLE}} for r in rows]
            self.send_json(items)
        elif self.path == "/api/review":
            with lock:
                queue = json.loads(REVIEW_QUEUE.read_text(encoding="utf-8")) if REVIEW_QUEUE.exists() else {}
                state = read_state()
            self.send_json({"queue": queue, "state": state})
        elif self.path == "/api/beat":
            items = beat_items()
            # blind: no pid, stratum or beat_cut_R
            self.send_json({"items": [{"id": i["id"], "duration": i["duration"], "cuts": i["cuts"]} for i in items],
                            "state": read_state().get("beatsync", {})})
        elif m := re.fullmatch(r"/video/(\d+)", self.path):
            self.send_video(m.group(1))
        elif m := re.fullmatch(r"/video_beat/(\d+)", self.path):
            item = next((i for i in beat_items() if str(i["id"]) == m.group(1)), None)
            self.stream_file(Path(item["file"]) if item else None)
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def send_video(self, stt: str):
        with lock:
            _, rows = read_sheet()
        row = next((r for r in rows if r["stt"] == stt), None)
        self.stream_file(Path(row["file"]) if row else None)

    def stream_file(self, path: Path | None):
        if path is None or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        size = path.stat().st_size
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        partial = False
        if rng and (m := re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip())):
            a, b = m.groups()
            if a == "" and b:          # suffix range: last b bytes
                start = max(0, size - int(b))
            else:
                start = int(a or 0)
                end = min(int(b), size - 1) if b else size - 1
            if start > end or start >= size:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            partial = True
        length = end - start + 1
        self.send_response(HTTPStatus.PARTIAL_CONTENT if partial else HTTPStatus.OK)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if partial:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        try:
            with path.open("rb") as f:
                f.seek(start)
                left = length
                while left > 0:
                    chunk = f.read(min(CHUNK, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
            pass  # browser cancelled the request (normal when seeking)

    def do_POST(self):
        if self.path == "/api/review_save":
            return self.save_review()
        if self.path != "/api/save":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if n > 10_000:
                raise ValueError("payload quá lớn")
            data = json.loads(self.rfile.read(n) or b"{}")
            stt = str(data.get("stt", ""))
            update = validate(data.get("fields", {}))
            with lock:
                fields, rows = read_sheet()
                row = next((r for r in rows if r["stt"] == stt), None)
                if row is None:
                    raise ValueError(f"không có stt {stt}")
                row.update(update)
                write_sheet(fields, rows)
            log(f"save stt={stt} {update}")
            self.send_json({"ok": True})
        except PermissionError:
            log("save failed: sheet locked")
            self.send_json({"ok": False, "error": "File CSV đang bị khoá (Excel đang mở?). Đóng Excel rồi lưu lại."},
                           HTTPStatus.CONFLICT)
        except (ValueError, json.JSONDecodeError) as e:
            self.send_json({"ok": False, "error": str(e)}, HTTPStatus.BAD_REQUEST)

    def save_review(self):
        """Review results live in a separate JSON file, so first-pass labels stay untouched."""
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if n > 20_000:
                raise ValueError("payload quá lớn")
            body = json.loads(self.rfile.read(n) or b"{}")
            kind, stt, data = body.get("kind"), str(body.get("stt", "")), body.get("data")
            if kind not in REVIEW_KINDS or not stt.isdigit() or not isinstance(data, dict):
                raise ValueError("kind/stt/data không hợp lệ")
            if kind == "music" and data.get("music") not in ("co", "khong", "khong_chac"):
                raise ValueError("music phải là co/khong/khong_chac")
            if kind == "beatsync" and data.get("beatsync") not in BEATSYNC_VALUES:
                raise ValueError("beatsync phải là co/mot_phan/khong/khong_danh_gia")
            with lock:
                state = read_state()
                state.setdefault(kind, {})[stt] = data
                tmp = REVIEW_STATE.with_suffix(".tmp")
                tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
                os.replace(tmp, REVIEW_STATE)
            log(f"review {kind} stt={stt} {json.dumps(data, ensure_ascii=False)}")
            self.send_json({"ok": True})
        except (ValueError, json.JSONDecodeError) as e:
            self.send_json({"ok": False, "error": str(e)}, HTTPStatus.BAD_REQUEST)


def beat_items() -> list[dict]:
    return json.loads(BEAT_QUEUE.read_text(encoding="utf-8"))["items"] if BEAT_QUEUE.exists() else []


def read_state() -> dict:
    return json.loads(REVIEW_STATE.read_text(encoding="utf-8")) if REVIEW_STATE.exists() else {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=None, help="default: this PC's Tailscale IPv4")
    ap.add_argument("--port", type=int, default=8501)
    args = ap.parse_args()
    host = args.host or tailscale_ip()
    if not host:
        raise SystemExit("Không tìm thấy IP Tailscale. Bật Tailscale hoặc dùng --host 127.0.0.1")
    BACKUP_DIR.mkdir(exist_ok=True)
    backup = BACKUP_DIR / f"annotation_sheet_{datetime.now():%Y%m%d_%H%M%S}.csv"
    shutil.copy2(SHEET, backup)
    if REVIEW_STATE.exists():
        shutil.copy2(REVIEW_STATE, BACKUP_DIR / f"review_state_{datetime.now():%Y%m%d_%H%M%S}.json")
    srv = ThreadingHTTPServer((host, args.port), Handler)
    log(f"start http://{host}:{args.port} backup={backup.name}")
    print(f"Annotation server: http://{host}:{args.port}  (backup: {backup.name})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
