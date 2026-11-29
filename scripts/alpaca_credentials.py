"""Receive existing paper API credentials on loopback without logging their values."""

import argparse
import hmac
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import stat
import time
from urllib.parse import parse_qs

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / "data/credentials/alpaca.json"


def validate_credentials(values):
    if set(values) != {"api_key_id", "secret_key"}:
        raise ValueError("Both the API Key and the Secret Key are required.")
    key, secret = values["api_key_id"], values["secret_key"]
    if not isinstance(key, str) or not re.fullmatch(r"PK[A-Z0-9]{14,126}", key):
        raise ValueError("Enter the Paper Trading API Key, which starts with PK.")
    if not isinstance(secret, str) or not re.fullmatch(r"[A-Za-z0-9_-]{16,256}", secret):
        raise ValueError("A valid Secret Key is missing; it is neither the endpoint nor the API Key.")
    return {"api_key_id": key, "secret_key": secret}


def save_credentials(path, values):
    values = validate_credentials(values)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.parent.is_symlink() or path.is_symlink():
        raise ValueError("The private path cannot be a symbolic link.")
    os.chmod(path.parent, 0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as output:
        json.dump(values, output)
        output.write("\n")


def load_credentials(path):
    if path.is_symlink() or stat.S_IMODE(path.stat().st_mode) & 0o077:
        raise ValueError("The key file must be private (permissions 600).")
    return validate_credentials(json.loads(path.read_bytes()))


def serve(path, timeout=600, port=0):
    token = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass  # Never log form fields, headers or URLs.

        def respond(self, status, message):
            payload = message.encode()
            self.send_response(status)
            for key, value in {
                "Content-Type": "text/html; charset=utf-8", "Content-Length": str(len(payload)),
                "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                # no-referrer makes native form POST Origin:null and breaks our
                # strict Origin check. same-origin preserves local provenance
                # while suppressing referrers to other origins. Never accept null.
                "Referrer-Policy": "same-origin",
                "Content-Security-Policy": "default-src 'none'; form-action 'self'; frame-ancestors 'none'",
            }.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(payload)

        def same_host(self):
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

        def do_GET(self):
            if self.path != "/" or not self.same_host():
                return self.respond(404, "Not available")
            self.respond(200, f'''<!doctype html><html lang="en"><meta charset="utf-8">
                <title>Local access to Alpaca data</title>
                <h1>Alpaca keys for checking the data</h1>
                <p>This page runs on your computer. Keys are stored only in a private
                file in the project.</p>
                <p>Only market-data requests are made. Enter both keys of your Paper
                account; the endpoint is not needed in these fields.</p>
                <form method="post" action="/save" autocomplete="off">
                <input type="hidden" name="token" value="{token}">
                <p><label>API Key (starts with PK)<br>
                <input name="api_key_id" type="password" required autocomplete="off" size="45"></label></p>
                <p><label>Secret Key<br>
                <input name="secret_key" type="password" required autocomplete="off" size="45"></label></p>
                <button>Save both keys locally</button></form>
                <p>If you only kept the API Key, the Secret Key is missing. Alpaca shows it
                when the pair is generated. Regenerating the pair invalidates the old one;
                do it only if no other program still needs it.</p></html>''')

        def do_POST(self):
            origin = f"http://127.0.0.1:{self.server.server_port}"
            if self.path != "/save" or not self.same_host() or self.headers.get("Origin") != origin:
                return self.respond(403, "Origin not allowed")
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4096:
                    raise ValueError("Invalid size")
                fields = parse_qs(self.rfile.read(size).decode(), keep_blank_values=True)
                if set(fields) != {"token", "api_key_id", "secret_key"} or any(len(v) != 1 for v in fields.values()):
                    raise ValueError("Missing fields")
                if not hmac.compare_digest(fields["token"][0], token):
                    raise ValueError("Form expired")
                save_credentials(path, {k: fields[k][0].strip() for k in ("api_key_id", "secret_key")})
            except (ValueError, FileExistsError):
                return self.respond(400, "Keys not saved. Check both fields; existing files are never overwritten.")
            self.respond(200, "<title>Keys saved</title><h1>Keys saved</h1><p>Keys saved locally. Their values are not shown. You can close this page.</p>")
            self.server.saved = True

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        server.timeout = 1
        server.saved = False
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        until = time.monotonic() + timeout
        while not server.saved and time.monotonic() < until:
            server.handle_request()
        print("Credentials saved locally." if server.saved else "Form closed without saving.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    serve(args.out, args.timeout, args.port)
