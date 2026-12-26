"""A fake GitHub REST API for tests: the calls a GitHub App and Mirage's GitHub resource make.

Repos are local directories served as git trees and blobs. A private repo answers only an
installation token that covers it (404 otherwise, as GitHub hides private repos); a public one
answers anyone. The App's JWT is verified with its public key (RS256, ``iss`` = the app id).

    gh = FakeGitHub(app_id="42", public_key=pem).start()
    gh.add_repo("lantern-gm/tome-index", path, private=True, installation=7)
    ... GITHUB_API_URL = gh.url ...
    gh.stop()

Also usable as a script for a local rig (python fake_github.py PORT CONFIG.json, see main()).
"""
from __future__ import annotations

import base64
import hashlib
import json
import secrets
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ALLOWED = {"contents": "read", "metadata": "read"}


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class FakeGitHub:
    def __init__(self, app_id: str, public_key: str | bytes, *, token_ttl: float = 3600,
                 clock=time.time, grant: dict | None = None, port: int = 0):
        self.app_id = str(app_id)
        self.public_key = public_key
        self.token_ttl = token_ttl
        self.clock = clock
        self.grant = grant  # permissions to grant instead of the ones asked (to test a refusal)
        self.repos: dict[str, dict] = {}
        self.tokens: dict[str, dict] = {}
        self.calls: list[tuple[str, str, str]] = []  # (method, path, auth: jwt|token|anon|bad)
        self.port = port
        self._srv: ThreadingHTTPServer | None = None

    # ------------------------------------------------------------ setup
    def add_repo(self, slug: str, path: str | Path, *, private: bool = True,
                 installation: int | None = None, default_branch: str = "main") -> None:
        self.repos[slug.lower()] = {"slug": slug, "dir": Path(path), "private": private,
                                    "installation": installation, "default_branch": default_branch}

    def start(self) -> "FakeGitHub":
        gh = self

        class H(Handler):
            fake = gh

        self._srv = ThreadingHTTPServer(("127.0.0.1", self.port), H)
        self.port = self._srv.server_address[1]
        threading.Thread(target=self._srv.serve_forever, daemon=True).start()
        return self

    def stop(self) -> None:
        if self._srv:
            self._srv.shutdown()
            self._srv.server_close()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    # ------------------------------------------------------------ auth
    def _jwt_ok(self, tok: str) -> bool:
        import jwt
        try:
            claims = jwt.decode(tok, self.public_key, algorithms=["RS256"],
                                options={"require": ["iat", "exp", "iss"], "verify_exp": False,
                                         "verify_iat": False, "verify_nbf": False})
        except jwt.PyJWTError:
            return False
        now = self.clock()  # the fake's own clock (tests move it)
        return (str(claims.get("iss")) == self.app_id and claims["exp"] - claims["iat"] <= 660
                and claims["iat"] - 90 <= now < claims["exp"])

    def auth(self, header: str | None) -> tuple[str, dict | None]:
        if not header or not header.startswith("Bearer ") or not header[7:].strip():
            return "anon", None
        tok = header[7:].strip()
        if tok.count(".") == 2 and self._jwt_ok(tok):
            return "jwt", None
        t = self.tokens.get(tok)
        if t and t["expires"] > self.clock():
            return "token", t
        return "bad", None

    def can_read(self, repo: dict, kind: str, tok: dict | None) -> bool:
        if not repo["private"]:
            return kind in ("anon", "token", "jwt")
        return kind == "token" and repo["slug"].lower() in tok["repos"]

    # ------------------------------------------------------------ git objects
    @staticmethod
    def blob_sha(data: bytes) -> str:
        return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()

    def tree(self, repo: dict) -> list[dict]:
        root: Path = repo["dir"]
        out = []
        for p in sorted(root.rglob("*")):
            rel = p.relative_to(root).as_posix()
            if any(part.startswith(".git") for part in p.relative_to(root).parts):
                continue
            if p.is_dir():
                out.append({"path": rel, "mode": "040000", "type": "tree",
                            "sha": hashlib.sha1(rel.encode()).hexdigest()})
            else:
                data = p.read_bytes()
                out.append({"path": rel, "mode": "100644", "type": "blob",
                            "sha": self.blob_sha(data), "size": len(data)})
        return out

    def blob(self, repo: dict, sha: str) -> bytes | None:
        for p in repo["dir"].rglob("*"):
            if p.is_file() and self.blob_sha(p.read_bytes()) == sha:
                return p.read_bytes()
        return None


class Handler(BaseHTTPRequestHandler):
    fake: FakeGitHub
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # quiet
        pass

    def _send(self, status: int, body=None, *, raw: bytes | None = None, ctype="application/json"):
        data = raw if raw is not None else (b"" if body is None else json.dumps(body).encode())
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def do_GET(self):
        self._route("GET")

    def do_POST(self):
        self._route("POST")

    def _route(self, method: str):
        gh = self.fake
        u = urlparse(self.path)
        parts = [unquote(x) for x in u.path.strip("/").split("/")]
        q = parse_qs(u.query)
        kind, tok = gh.auth(self.headers.get("Authorization"))
        gh.calls.append((method, u.path, kind))
        if kind == "bad":
            return self._send(401, {"message": "Bad credentials"})
        # POST /app/installations/{id}/access_tokens
        if method == "POST" and parts[:2] == ["app", "installations"] and len(parts) == 4 \
                and parts[3] == "access_tokens":
            if kind != "jwt":
                return self._send(401, {"message": "A JSON web token could not be decoded"})
            inst = int(parts[2])
            body = self._body()
            mine = {s for s, r in gh.repos.items() if r["installation"] == inst}
            if not mine:
                return self._send(404, {"message": "Not Found"})
            names = body.get("repositories")
            want = {s for s in mine if s.split("/", 1)[1] in names} if names else mine
            if names and len(want) != len(names):
                return self._send(422, {"message": "There is at least one repository that does not "
                                                   "exist or is not accessible to the parent installation."})
            perms = body.get("permissions") or dict(ALLOWED)
            if any(ALLOWED.get(k) != v for k, v in perms.items()):
                return self._send(422, {"message": "The permissions requested are not granted to this installation."})
            token = "ghs_" + secrets.token_hex(16)
            exp = gh.clock() + gh.token_ttl
            gh.tokens[token] = {"installation": inst, "repos": want, "expires": exp}
            return self._send(201, {"token": token, "expires_at": _iso(exp),
                                    "permissions": gh.grant or perms, "repository_selection": "selected"})
        if len(parts) < 3 or parts[0] != "repos" or method != "GET":
            return self._send(404, {"message": "Not Found"})
        slug = f"{parts[1]}/{parts[2]}".lower()
        repo = gh.repos.get(slug)
        rest = parts[3:]
        if rest == ["installation"]:
            if kind != "jwt":
                return self._send(401, {"message": "A JSON web token could not be decoded"})
            if not repo or repo["installation"] is None:
                return self._send(404, {"message": "Not Found"})
            return self._send(200, {"id": repo["installation"], "app_id": int(gh.app_id),
                                    "account": {"login": parts[1]}})
        if not repo or not gh.can_read(repo, kind, tok):
            return self._send(404, {"message": "Not Found"})
        if not rest:
            return self._send(200, {"full_name": repo["slug"], "name": parts[2], "private": repo["private"],
                                    "visibility": "private" if repo["private"] else "public",
                                    "default_branch": repo["default_branch"]})
        if rest[:2] == ["git", "trees"]:
            return self._send(200, {"sha": "0" * 40, "tree": gh.tree(repo), "truncated": False})
        if rest[:2] == ["git", "blobs"] and len(rest) == 3:
            data = gh.blob(repo, rest[2])
            if data is None:
                return self._send(404, {"message": "Not Found"})
            return self._send(200, {"sha": rest[2], "size": len(data), "encoding": "base64",
                                    "content": base64.b64encode(data).decode()})
        if rest[:1] == ["contents"]:
            p = repo["dir"].joinpath(*rest[1:])
            if not p.is_file() or ".." in rest:
                return self._send(404, {"message": "Not Found"})
            data = p.read_bytes()
            if "raw" in (self.headers.get("Accept") or ""):
                return self._send(200, raw=data, ctype="application/octet-stream")
            return self._send(200, {"type": "file", "path": "/".join(rest[1:]), "size": len(data),
                                    "encoding": "base64", "content": base64.b64encode(data).decode()})
        return self._send(404, {"message": "Not Found"})


def main() -> None:
    """``python fake_github.py PORT CONFIG.json``; CONFIG: {app_id, public_key_file, token_ttl?,
    repos: [{slug, dir, private, installation}]}. The config is read again on each request
    for its repos' ``private`` flag, so a rig can turn a repo public mid-walk."""
    port, cfg_path = int(sys.argv[1]), Path(sys.argv[2])
    cfg = json.loads(cfg_path.read_text())
    gh = FakeGitHub(cfg["app_id"], Path(cfg["public_key_file"]).read_bytes(),
                    token_ttl=cfg.get("token_ttl", 3600), port=port)

    def load():
        c = json.loads(cfg_path.read_text())
        gh.repos.clear()
        for r in c["repos"]:
            gh.add_repo(r["slug"], r["dir"], private=r.get("private", True), installation=r.get("installation"))

    load()
    orig = gh.auth

    def auth(header):
        load()
        return orig(header)

    gh.auth = auth
    gh.start()
    print(f"fake GitHub at {gh.url}", flush=True)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
