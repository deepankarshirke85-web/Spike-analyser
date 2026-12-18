"""Spike Analyzer web UI.  Run:  venv\\Scripts\\python.exe app.py  ->  http://localhost:8765"""
import json
import mimetypes
import os
import re
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOADS = os.path.join(BASE_DIR, "uploads")
RESULTS = os.path.join(BASE_DIR, "results")
STATIC = os.path.join(BASE_DIR, "static")
VIDEO_EXT = (".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv")
PORT = 8765

os.makedirs(UPLOADS, exist_ok=True)
os.makedirs(RESULTS, exist_ok=True)

job = {"video": None, "state": "idle", "done": 0, "total": 1, "error": None}
job_lock = threading.Lock()
cancel_flag = threading.Event()


def video_path(name):
    name = os.path.basename(name)
    for d in (UPLOADS, BASE_DIR):
        p = os.path.join(d, name)
        if os.path.isfile(p) and name.lower().endswith(VIDEO_EXT):
            return p
    return None


def result_path(name):
    return os.path.join(RESULTS, os.path.basename(name) + ".json")


def list_videos():
    seen, out = set(), []
    for d in (UPLOADS, BASE_DIR):
        for f in sorted(os.listdir(d)):
            if f.lower().endswith(VIDEO_EXT) and f not in seen:
                seen.add(f)
                p = os.path.join(d, f)
                summary = None
                rp = result_path(f)
                if os.path.isfile(rp):
                    with open(rp) as fh:
                        summary = json.load(fh).get("summary")
                out.append({"name": f, "size": os.path.getsize(p), "summary": summary})
    return out


def run_job(name, path):
    try:
        import analyzer  # heavy import (torch, mediapipe) – only when needed

        def progress(done, total):
            job.update(done=done, total=total)

        data = analyzer.analyze(path, progress, cancel_flag.is_set)
        if cancel_flag.is_set():
            job.update(state="idle", error=None)
            return
        with open(result_path(name), "w") as fh:
            json.dump(data, fh, separators=(",", ":"))
        job.update(state="done")
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        job.update(state="error", error=str(e))


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    # ---------- helpers ----------
    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path, ctype=None):
        size = os.path.getsize(path)
        ctype = ctype or mimetypes.guess_type(path)[0] or "application/octet-stream"
        start, end, code = 0, size - 1, 200
        rng = self.headers.get("Range")
        if rng:
            m = re.match(r"bytes=(\d*)-(\d*)", rng)
            if m:
                if m.group(1):
                    start = int(m.group(1))
                    if m.group(2):
                        end = min(int(m.group(2)), size - 1)
                elif m.group(2):
                    start = max(0, size - int(m.group(2)))
                code = 206
        length = end - start + 1
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        try:
            with open(path, "rb") as fh:
                fh.seek(start)
                left = length
                while left > 0:
                    chunk = fh.read(min(65536, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            pass

    # ---------- routes ----------
    def do_GET(self):
        u = urlparse(self.path)
        p = unquote(u.path)
        if p in ("/", "/index.html"):
            return self.send_file(os.path.join(STATIC, "index.html"), "text/html; charset=utf-8")
        if p == "/api/videos":
            return self.send_json(list_videos())
        if p == "/api/status":
            return self.send_json(job)
        if p.startswith("/api/result/"):
            rp = result_path(p[len("/api/result/"):])
            if not os.path.isfile(rp):
                return self.send_json({"error": "not analysed yet"}, 404)
            return self.send_file(rp, "application/json")
        if p.startswith("/video/"):
            vp = video_path(p[len("/video/"):])
            if vp:
                return self.send_file(vp)
        self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == "/api/upload":
            name = os.path.basename(q.get("name", ["upload.mp4"])[0])
            if not name.lower().endswith(VIDEO_EXT):
                return self.send_json({"error": "unsupported file type"}, 400)
            n = int(self.headers.get("Content-Length", 0))
            with open(os.path.join(UPLOADS, name), "wb") as fh:
                left = n
                while left > 0:
                    chunk = self.rfile.read(min(1 << 20, left))
                    if not chunk:
                        break
                    fh.write(chunk)
                    left -= len(chunk)
            return self.send_json({"name": name})
        if u.path == "/api/analyze":
            name = q.get("video", [""])[0]
            path = video_path(name)
            if not path:
                return self.send_json({"error": "video not found"}, 404)
            with job_lock:
                if job["state"] == "running":
                    return self.send_json({"error": "a job is already running"}, 409)
                cancel_flag.clear()
                job.update(video=name, state="running", done=0, total=1, error=None)
            threading.Thread(target=run_job, args=(name, path), daemon=True).start()
            return self.send_json(job)
        if u.path == "/api/cancel":
            cancel_flag.set()
            return self.send_json({"ok": True})
        self.send_json({"error": "not found"}, 404)


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Spike Analyzer running at http://localhost:{PORT}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
