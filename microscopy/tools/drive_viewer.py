"""Agent-friendly verification CLI and executable surface map for microscopy viewers.

Subcommands:
  doctor  Read-only environment check (Python, Chromium, demo fixture, surfaces).
  up      Start a synthetic demo viewer on loopback (--port 0); prints session JSON.
  check   Verify mapped surfaces (HTTP/MIME + headless Chromium DOM, console, save/reload).
  shot    Capture a headless Chromium PNG screenshot of a live URL or demo surface.
  down    Stop only the server PID started by `up` (preserves evidence_dir).

Exit codes: 0 = passed/ready, 1 = check or runtime failure, 2 = blocked (e.g., no browser).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

# Executable Feature Map: every interactive viewer surface, its launcher, assets, and DOM contract.
SURFACES = {
    "workbench": {
        "launcher": "python -m microscopy.workbench <project> --port 0",
        "routes": [
            {
                "name": "workbench",
                "path": "/",
                "assets": [
                    ("/viewer.js", "javascript"),
                    ("/manual_ui.js", "javascript"),
                    ("/style.css", "text/css"),
                ],
                "required_ids": [
                    "projectTitle", "revisionBadge", "founderList",
                    "frameImage", "notes", "saveReview", "globalStatus",
                ],
                "interactive": "workbench_save_reload",
            },
        ],
    },
    "position_viewer": {
        "launcher": "python -m microscopy.position_viewer serve --cache-dir <cache> --project-dir <project> --hub-dir <hub> --no-auth --port 0",
        "routes": [
            {
                "name": "position",
                "path": "/position",
                "assets": [
                    ("/position.js", "javascript"),
                    ("/position.css", "text/css"),
                ],
                "required_ids": ["viewer-title", "pos", "to-explorer", "review", "channels"],
            },
            {
                "name": "explorer",
                "path": "/data-explorer",
                "assets": [],
                "required_ids": ["title", "explorer-wrap", "filters", "axis-x", "axis-y"],
            },
            {
                "name": "hub",
                "path": "/hub",
                "assets": [],
                "required_ids": ["hub-home-link", "folder-grid", "btn-new", "btn-refresh"],
            },
        ],
    },
    "legacy_viewer": {
        "launcher": "python -m microscopy serve <project> --port 0",
        "routes": [
            {
                "name": "legacy_viewer",
                "path": "/",
                "assets": [
                    ("/app.js", "javascript"),
                    ("/style.css", "text/css"),
                ],
                "required_ids": ["status", "founders", "canvas", "decision"],
            },
        ],
    },
}


def find_chromium() -> str | None:
    """Locate an installed Chromium/Chrome/Edge executable across Linux, macOS, and Windows."""
    override = os.environ.get("LAB_MICROSCOPY_BROWSER")
    if override and Path(override).is_file():
        return override
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome"):
        found = shutil.which(name)
        if found and Path(found).is_file():
            return found
    for path in (
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
    ):
        if Path(path).is_file():
            return path
    return None


def _http_get(url: str, timeout: float = 10.0) -> tuple[int, str, bytes]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status, (resp.headers.get("Content-Type") or "").lower(), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, (exc.headers.get("Content-Type") or "").lower(), exc.read()


def _wait_for_url(proc: subprocess.Popen, log_path: Path, timeout: float = 25.0) -> str:
    """Tail log_path until the server prints a loopback http://127.0.0.1:<port> URL."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
        m = re.search(r"http://127\.0\.0\.1:\d+[^\s]*", text)
        if m:
            parsed = urlparse(m.group(0).rstrip(".,)"))
            base = f"{parsed.scheme}://{parsed.netloc}"
            for _ in range(40):
                try:
                    _http_get(base + "/", timeout=2.0)
                    return base
                except Exception:
                    time.sleep(0.1)
            return base
        if proc.poll() is not None:
            raise RuntimeError(f"Viewer exited early (code {proc.returncode}): {text}")
        time.sleep(0.05)
    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    raise TimeoutError(f"Timed out waiting for viewer URL. Output: {text}")


def _prepare_demo(work_dir: Path, surface: str) -> dict[str, Path]:
    import contextlib
    from microscopy.demo import create

    demo_base = work_dir / "demo"
    proj_dir = demo_base / "project"
    if not (proj_dir / "project.json").is_file():
        with contextlib.redirect_stdout(sys.stderr):
            proj_dir = create(demo_base).root
    paths = {"project": proj_dir}
    if surface == "position_viewer":
        from microscopy.position_viewer.cache import build_project_viewer_cache

        cache_dir = work_dir / "position_cache"
        if not (cache_dir / "positions.json").is_file():
            with contextlib.redirect_stdout(sys.stderr):
                build_project_viewer_cache(proj_dir, cache_dir)
        hub_dir = work_dir / "hub"
        hub_dir.mkdir(parents=True, exist_ok=True)
        paths["cache"] = cache_dir
        paths["hub"] = hub_dir
    return paths


def _launch_server(
    surface: str, work_dir: Path, *, read_only: bool = False, detach: bool = False,
) -> tuple[subprocess.Popen, str, dict[str, Path]]:
    paths = _prepare_demo(work_dir, surface)
    if surface == "workbench":
        cmd = [sys.executable, "-u", "-m", "microscopy.workbench", str(paths["project"]), "--port", "0"]
        if read_only:
            cmd.append("--read-only")
    elif surface == "position_viewer":
        cmd = [
            sys.executable, "-u", "-m", "microscopy.position_viewer", "serve",
            "--cache-dir", str(paths["cache"]),
            "--project-dir", str(paths["project"]),
            "--hub-dir", str(paths["hub"]),
            "--no-auth", "--port", "0",
        ]
    elif surface == "legacy_viewer":
        cmd = [sys.executable, "-u", "-m", "microscopy", "serve", str(paths["project"]), "--port", "0"]
    else:
        raise ValueError(f"Unknown surface: {surface}")

    env = dict(os.environ, PYTHONUNBUFFERED="1")
    log_path = work_dir / f"{surface}.log"
    popen_kwargs = {}
    if detach and os.name != "nt":
        popen_kwargs["start_new_session"] = True
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env, **popen_kwargs,
        )
    try:
        url = _wait_for_url(proc, log_path)
    except Exception:
        _terminate_pid(proc.pid)
        raise
    return proc, url, paths


def _terminate_pid(pid: int) -> bool:
    """Stop only the exact process ID we started; never kill by process name."""
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return False
    except PermissionError:
        return False
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
            time.sleep(0.1)
        except ProcessLookupError:
            return True
        except PermissionError:
            return True
    try:
        if hasattr(signal, "SIGKILL"):
            os.kill(pid, signal.SIGKILL)
        else:
            os.kill(pid, signal.SIGTERM)
    except OSError:
        pass
    return True


def _check_http_route(base_url: str, route: dict) -> dict:
    errors = []
    status, ctype, body = _http_get(base_url + route["path"])
    if status != 200:
        errors.append(f"GET {route['path']} returned HTTP {status}")
    if "text/html" not in ctype:
        errors.append(f"GET {route['path']} returned unexpected Content-Type {ctype!r}")
    html_text = body.decode("utf-8", errors="replace")
    missing_ids = [
        el_id for el_id in route["required_ids"]
        if f'id="{el_id}"' not in html_text and f"id='{el_id}'" not in html_text
    ]
    if missing_ids:
        errors.append(f"Missing required HTML IDs on {route['path']}: {missing_ids}")

    asset_results = []
    for asset_path, expected_mime in route.get("assets", []):
        st, ct, _ = _http_get(base_url + asset_path)
        ok = st == 200 and expected_mime in ct
        asset_results.append({"path": asset_path, "status": st, "content_type": ct, "ok": ok})
        if not ok:
            errors.append(f"Asset {asset_path} expected 200 + {expected_mime!r}, got {st} + {ct!r}")

    return {
        "route": route["path"],
        "name": route["name"],
        "http_status": status,
        "content_type": ctype,
        "assets": asset_results,
        "missing_ids": missing_ids,
        "ok": not errors,
        "errors": errors,
    }


class _CDPClient:
    """Minimal stdlib RFC 6455 WebSocket client for Chrome DevTools Protocol."""

    def __init__(self, ws_url: str, timeout: float = 20.0):
        parsed = urlparse(ws_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("CDP WebSocket handshake closed")
            buf += chunk
        header, self._buf = buf.split(b"\r\n\r\n", 1)
        if b"101" not in header.splitlines()[0]:
            raise ConnectionError(f"CDP upgrade failed: {header.decode('latin1', errors='replace')}")
        expected = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        ).decode("ascii")
        if expected.encode("ascii") not in header:
            raise ConnectionError("Invalid WebSocket accept key")
        self._id = 0
        self.events: list[dict] = []

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass

    def _recv_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("CDP WebSocket closed unexpectedly")
            self._buf += chunk
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def _send_text(self, text: str):
        payload = text.encode("utf-8")
        mask = os.urandom(4)
        header = bytearray([0x81])
        length = len(payload)
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def _recv_message(self) -> dict:
        fragments = []
        while True:
            b1, b2 = self._recv_exact(2)
            fin = bool(b1 & 0x80)
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F
            if length == 126:
                (length,) = struct.unpack("!H", self._recv_exact(2))
            elif length == 127:
                (length,) = struct.unpack("!Q", self._recv_exact(8))
            mask = self._recv_exact(4) if masked else None
            data = self._recv_exact(length)
            if mask is not None:
                data = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
            if opcode == 0x8:
                raise ConnectionError("CDP peer closed connection")
            if opcode == 0x9:  # ping -> pong
                self.sock.sendall(b"\x8a\x80" + os.urandom(4))
                continue
            if opcode == 0xA:  # pong
                continue
            fragments.append(data)
            if fin:
                return json.loads(b"".join(fragments).decode("utf-8"))

    def send(self, method: str, params: dict | None = None) -> dict:
        self._id += 1
        req_id = self._id
        self._send_text(json.dumps({"id": req_id, "method": method, "params": params or {}}))
        while True:
            msg = self._recv_message()
            if msg.get("id") == req_id:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} failed: {msg['error']}")
                return msg.get("result", {})
            if "method" in msg:
                self.events.append(msg)

    def drain(self, seconds: float = 0.2):
        prev = self.sock.gettimeout()
        self.sock.settimeout(seconds)
        try:
            while True:
                msg = self._recv_message()
                if "method" in msg:
                    self.events.append(msg)
        except socket.timeout:
            pass
        finally:
            self.sock.settimeout(prev)

    def eval_js(self, expr: str):
        res = self.send("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")


class _HeadlessBrowser:
    """Launch an isolated headless Chromium instance on an ephemeral CDP port."""

    def __init__(self, browser_path: str, profile_dir: Path):
        self.browser_path = browser_path
        self.profile_dir = profile_dir
        self.proc: subprocess.Popen | None = None
        self.cdp: _CDPClient | None = None

    def __enter__(self) -> _CDPClient:
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            self.browser_path,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-extensions",
            "--disable-background-networking",
            "--remote-debugging-port=0",
            f"--user-data-dir={self.profile_dir}",
            "--window-size=1280,900",
            "about:blank",
        ]
        self.proc = subprocess.Popen(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
        )
        assert self.proc.stderr is not None
        deadline = time.monotonic() + 20.0
        ws_browser = None
        stderr_lines = []
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"Chromium exited early ({self.proc.returncode}): {''.join(stderr_lines)}")
            line = self.proc.stderr.readline()
            if not line:
                time.sleep(0.05)
                continue
            stderr_lines.append(line)
            m = re.search(r"DevTools listening on (ws://[^\s]+)", line)
            if m:
                ws_browser = m.group(1)
                break
        if not ws_browser:
            raise TimeoutError(f"Chromium did not expose DevTools port: {''.join(stderr_lines)}")

        parsed = urlparse(ws_browser)
        targets = json.loads(urllib.request.urlopen(f"http://{parsed.hostname}:{parsed.port}/json/list", timeout=10).read())
        page = next((t for t in targets if t.get("type") == "page" and t.get("webSocketDebuggerUrl")), None)
        if page is None:
            raise RuntimeError(f"No debuggable page target in Chromium: {targets}")
        self.cdp = _CDPClient(page["webSocketDebuggerUrl"])
        self.cdp.send("Page.enable")
        self.cdp.send("Runtime.enable")
        self.cdp.send("Network.enable")
        return self.cdp

    def __exit__(self, *_exc):
        if self.cdp is not None:
            self.cdp.close()
        if self.proc is not None:
            _terminate_pid(self.proc.pid)
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass


def _wait_js(cdp: _CDPClient, expr: str, timeout: float = 15.0):
    deadline = time.monotonic() + timeout
    last_err = None
    while time.monotonic() < deadline:
        try:
            val = cdp.eval_js(expr)
            if val:
                return val
        except RuntimeError as exc:
            last_err = exc
        cdp.drain(0.15)
    suffix = f" (last error: {last_err})" if last_err else ""
    raise TimeoutError(f"Timed out waiting for condition: {expr}{suffix}")


def _browser_check_route(
    cdp: _CDPClient,
    base_url: str,
    route: dict,
    *,
    project_dir: Path | None = None,
    screenshot_path: Path | None = None,
) -> dict:
    cdp.events.clear()
    url = base_url + route["path"]
    cdp.send("Page.navigate", {"url": url})
    _wait_js(cdp, "document.readyState === 'complete'", timeout=15.0)
    cdp.drain(0.5)

    req_ids = route["required_ids"]
    missing_ids = cdp.eval_js(
        f"({json.dumps(req_ids)}).filter(id => !document.getElementById(id))"
    )

    errors = []
    external_warnings = []
    if missing_ids:
        errors.append(f"Missing DOM IDs after load: {missing_ids}")

    interactive_result = None
    if route.get("interactive") == "workbench_save_reload":
        _wait_js(
            cdp,
            "document.querySelectorAll('#founderList button').length > 0 "
            "&& document.getElementById('frameImage')?.complete "
            "&& document.getElementById('frameImage')?.naturalWidth > 0 "
            "&& /Ready\\./.test(document.getElementById('globalStatus')?.textContent || '')",
            timeout=15.0,
        )
        marker = f"drive_viewer_probe_{int(time.time())}"
        cdp.eval_js(
            f"(() => {{"
            f"const n = document.getElementById('notes');"
            f"n.value = {json.dumps(marker)};"
            f"n.dispatchEvent(new Event('input', {{bubbles: true}}));"
            f"document.getElementById('saveReview').click();"
            f"return true;"
            f"}})()"
        )
        _wait_js(cdp, "document.getElementById('revisionBadge')?.textContent === 'Revision 1'", timeout=15.0)
        # Mark the pre-reload window so we only inspect the fresh post-reload document once init() completes.
        cdp.eval_js("window.__driveViewerBeforeReload = true")
        cdp.send("Page.reload", {"ignoreCache": True})
        _wait_js(
            cdp,
            "window.__driveViewerBeforeReload === undefined "
            "&& document.readyState === 'complete' "
            "&& document.querySelectorAll('#founderList button').length > 0 "
            "&& document.getElementById('revisionBadge')?.textContent === 'Revision 1' "
            "&& /Ready\\./.test(document.getElementById('globalStatus')?.textContent || '')",
            timeout=15.0,
        )
        reloaded_note = cdp.eval_js("document.getElementById('notes')?.value || ''")
        if reloaded_note != marker:
            errors.append(f"Reloaded note mismatch: expected {marker!r}, got {reloaded_note!r}")
        stored_ops = None
        if project_dir is not None:
            from microscopy.storage import Project

            p = Project(project_dir)
            rev = p.review(p.latest_run())
            stored_ops = len(rev.get("operations", []))
            if rev.get("revision") != 1 or stored_ops < 1:
                errors.append(f"SQLite review store mismatch: revision={rev.get('revision')}, ops={stored_ops}")
        interactive_result = {"note_marker": marker, "reloaded_note_matches": reloaded_note == marker, "stored_ops": stored_ops}

    cdp.drain(0.3)

    same_origin = base_url.rstrip("/")
    for ev in cdp.events:
        method = ev.get("method")
        params = ev.get("params", {})
        if method == "Runtime.exceptionThrown":
            desc = params.get("exceptionDetails", {}).get("exception", {}).get("description") or str(params)
            errors.append(f"Uncaught JS exception: {desc[:300]}")
        elif method == "Runtime.consoleAPICalled" and params.get("type") == "error":
            text = " ".join(str(a.get("value", a.get("description", ""))) for a in params.get("args", []))
            if same_origin in text or "http" not in text:
                errors.append(f"Console error: {text[:300]}")
            else:
                external_warnings.append(f"External console error: {text[:200]}")
        elif method == "Network.responseReceived":
            resp = params.get("response", {})
            r_url = resp.get("url", "")
            r_status = resp.get("status", 0)
            r_mime = (resp.get("mimeType") or "").lower()
            if r_url.startswith(same_origin):
                path_only = urlparse(r_url).path
                if r_status >= 400 and path_only != "/favicon.ico":
                    errors.append(f"Same-origin HTTP {r_status} for {r_url}")
                if path_only.endswith(".js") and "javascript" not in r_mime:
                    errors.append(f"Wrong JS MIME type for {path_only}: {r_mime!r}")
                if path_only.endswith(".css") and "css" not in r_mime:
                    errors.append(f"Wrong CSS MIME type for {path_only}: {r_mime!r}")
            elif r_status >= 400:
                external_warnings.append(f"External HTTP {r_status} for {r_url}")

    shot_saved = None
    if screenshot_path is not None:
        screenshot_path.parent.mkdir(parents=True, exist_ok=True)
        shot = cdp.send("Page.captureScreenshot", {"format": "png"})
        screenshot_path.write_bytes(base64.b64decode(shot["data"]))
        shot_saved = str(screenshot_path)

    return {
        "route": route["path"],
        "name": route["name"],
        "missing_ids": missing_ids,
        "interactive": interactive_result,
        "screenshot": shot_saved,
        "external_warnings": external_warnings,
        "ok": not errors,
        "errors": errors,
    }


def cmd_doctor(_args) -> int:
    browser = find_chromium()
    node = shutil.which("node")
    demo_ok = True
    demo_err = None
    try:
        import microscopy.demo  # noqa: F401
    except Exception as exc:
        demo_ok = False
        demo_err = str(exc)

    status = "ready" if (browser and demo_ok) else "blocked"
    hint = None
    if not demo_ok:
        hint = f"microscopy.demo import failed ({demo_err}); install repo dependencies (`pip install -e '.[test]'`)."
    elif not browser:
        hint = (
            "No Chromium/Chrome/Edge browser found. Install chromium/google-chrome or set LAB_MICROSCOPY_BROWSER; "
            "meanwhile run `check --http-only` for HTTP/MIME checks."
        )
    out = {
        "ok": status == "ready",
        "status": status,
        "python": sys.executable,
        "browser": browser,
        "node": node,
        "demo_importable": demo_ok,
        "surfaces": {name: {"launcher": cfg["launcher"], "routes": [r["path"] for r in cfg["routes"]]} for name, cfg in SURFACES.items()},
        "hint": hint,
    }
    print(json.dumps(out, indent=2))
    return 0 if out["ok"] else 2


def cmd_up(args) -> int:
    work_dir = Path(args.work_dir) if args.work_dir else Path(tempfile.mkdtemp(prefix=f"drive-viewer-{args.surface}-"))
    work_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir = Path(args.evidence_dir) if args.evidence_dir else Path(tempfile.mkdtemp(prefix="drive-viewer-evidence-"))
    evidence_dir.mkdir(parents=True, exist_ok=True)

    proc, url, paths = _launch_server(args.surface, work_dir, read_only=args.read_only, detach=True)
    state_file = work_dir / "session.json"
    session = {
        "ok": True,
        "surface": args.surface,
        "url": url,
        "pid": proc.pid,
        "project_dir": str(paths["project"]),
        "work_dir": str(work_dir),
        "evidence_dir": str(evidence_dir),
        "state_file": str(state_file),
        "read_only": bool(args.read_only),
    }
    state_file.write_text(json.dumps(session, indent=2), encoding="utf-8")
    print(json.dumps(session, indent=2))
    return 0


def cmd_down(args) -> int:
    state_path = Path(args.state) if args.state else None
    pid = args.pid
    work_dir = None
    evidence_dir = None
    if state_path is not None:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        pid = data.get("pid")
        work_dir = Path(data["work_dir"]) if data.get("work_dir") else None
        evidence_dir = data.get("evidence_dir")
    if not pid:
        print(json.dumps({"ok": False, "error": "Provide --state FILE or --pid PID"}), file=sys.stderr)
        return 1
    stopped = _terminate_pid(int(pid))
    if args.clean_work_dir and work_dir and work_dir.is_dir():
        if evidence_dir and Path(evidence_dir).resolve().is_relative_to(work_dir.resolve()):
            pass  # Never delete evidence_dir during teardown.
        else:
            shutil.rmtree(work_dir, ignore_errors=True)
    print(json.dumps({"ok": True, "pid": int(pid), "stopped": stopped, "evidence_dir": evidence_dir}, indent=2))
    return 0


def cmd_shot(args) -> int:
    browser = find_chromium()
    if not browser:
        out = {
            "ok": False,
            "status": "blocked",
            "error": "No Chromium/Chrome/Edge browser found; cannot capture screenshot.",
            "hint": "Install chromium/google-chrome or set LAB_MICROSCOPY_BROWSER.",
        }
        print(json.dumps(out, indent=2))
        return 2

    out_path = Path(args.out)
    tmp_dir = Path(tempfile.mkdtemp(prefix="drive-viewer-shot-"))
    proc = None
    try:
        if args.url:
            target_url = args.url
        else:
            proc, base_url, _ = _launch_server(args.surface, tmp_dir)
            first_path = SURFACES[args.surface]["routes"][0]["path"]
            target_url = base_url + first_path
        with _HeadlessBrowser(browser, tmp_dir / "profile") as cdp:
            cdp.send("Page.navigate", {"url": target_url})
            _wait_js(cdp, "document.readyState === 'complete'", timeout=15.0)
            cdp.drain(0.6)
            shot = cdp.send("Page.captureScreenshot", {"format": "png"})
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(base64.b64decode(shot["data"]))
    finally:
        if proc is not None:
            _terminate_pid(proc.pid)
        shutil.rmtree(tmp_dir, ignore_errors=True)

    exists = out_path.is_file() and out_path.stat().st_size > 0
    print(json.dumps({"ok": exists, "url": target_url, "out": str(out_path), "bytes": out_path.stat().st_size if exists else 0}, indent=2))
    return 0 if exists else 1


def cmd_check(args) -> int:
    selected = list(SURFACES) if args.surface == "all" else [args.surface]
    browser = None if args.http_only else find_chromium()
    browser_blocked = (not args.http_only) and (browser is None)
    evidence_dir = Path(args.evidence_dir) if args.evidence_dir else None
    if evidence_dir is not None:
        evidence_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    all_http_ok = True
    all_browser_ok = True

    for name in selected:
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"drive-viewer-check-{name}-"))
        proc = None
        try:
            proc, base_url, paths = _launch_server(name, tmp_dir)
            http_routes = []
            for route in SURFACES[name]["routes"]:
                r_res = _check_http_route(base_url, route)
                http_routes.append(r_res)
                if not r_res["ok"]:
                    all_http_ok = False

            browser_routes = []
            if browser is not None:
                with _HeadlessBrowser(browser, tmp_dir / "profile") as cdp:
                    for route in SURFACES[name]["routes"]:
                        shot_path = (evidence_dir / f"{name}-{route['name']}.png") if evidence_dir else None
                        b_res = _browser_check_route(
                            cdp, base_url, route, project_dir=paths["project"], screenshot_path=shot_path,
                        )
                        browser_routes.append(b_res)
                        if not b_res["ok"]:
                            all_browser_ok = False

            results[name] = {
                "launcher": SURFACES[name]["launcher"],
                "http": http_routes,
                "browser": browser_routes if browser is not None else "skipped_http_only" if args.http_only else "blocked_no_browser",
            }
        finally:
            if proc is not None:
                _terminate_pid(proc.pid)
            shutil.rmtree(tmp_dir, ignore_errors=True)

    if not all_http_ok or (browser is not None and not all_browser_ok):
        status = "failed"
        code = 1
    elif browser_blocked:
        status = "blocked"
        code = 2
    else:
        status = "passed"
        code = 0

    summary = {
        "ok": code == 0,
        "status": status,
        "mode": "http-only" if args.http_only else ("browser" if browser else "http-only-browser-blocked"),
        "browser": browser,
        "evidence_dir": str(evidence_dir) if evidence_dir else None,
        "surfaces": results,
    }
    if browser_blocked:
        summary["hint"] = (
            "HTTP/MIME checks passed, but no Chromium browser was found for live DOM/JS/save-reload verification. "
            "Run on a machine with Chrome/Chromium/Edge (or pass --http-only for HTTP-only checks)."
        )
    print(json.dumps(summary, indent=2))
    return code


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="drive_viewer.py",
        description="Verify microscopy web viewers (Workbench, Position Viewer/Explorer/Hub, legacy viewer).",
    )
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Check Python, Chromium browser, demo project, and mapped surfaces.")

    up = sub.add_parser("up", help="Launch a synthetic demo viewer on loopback (--port 0) and print session JSON.")
    up.add_argument("--surface", choices=list(SURFACES), default="workbench")
    up.add_argument("--work-dir", help="Directory for demo project and session.json (default: temp dir).")
    up.add_argument("--evidence-dir", help="Directory for proof artifacts that survive `down`.")
    up.add_argument("--read-only", action="store_true", help="Launch Workbench in read-only mode.")

    chk = sub.add_parser("check", help="Run HTTP/MIME + headless Chromium checks across mapped surfaces.")
    chk.add_argument("--surface", choices=["all", *SURFACES], default="all")
    chk.add_argument("--evidence-dir", help="Directory to save PNG screenshots (survives cleanup).")
    chk.add_argument("--http-only", action="store_true", help="Run only HTTP/MIME/HTML-ID checks (no browser).")

    shot = sub.add_parser("shot", help="Capture a PNG screenshot of a live URL or freshly launched demo surface.")
    target = shot.add_mutually_exclusive_group(required=True)
    target.add_argument("--url", help="Already-running URL to screenshot.")
    target.add_argument("--surface", choices=list(SURFACES), help="Launch demo surface temporarily and screenshot it.")
    shot.add_argument("--out", required=True, help="Output PNG path.")

    down = sub.add_parser("down", help="Stop only the server PID started by `up` (never kills by process name).")
    down.add_argument("--state", help="Path to session.json printed by `up`.")
    down.add_argument("--pid", type=int, help="Explicit PID to stop if no state file is given.")
    down.add_argument("--clean-work-dir", action="store_true", help="Remove temporary work_dir while preserving evidence_dir.")

    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return {
        "doctor": cmd_doctor,
        "up": cmd_up,
        "check": cmd_check,
        "shot": cmd_shot,
        "down": cmd_down,
    }[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
