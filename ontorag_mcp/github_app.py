"""
GitHub App authentication for private dataset repos.

A dataset repo is read through Mirage's GitHub resource, which sends one bearer
token on every API call. With a GitHub App configured, that token is an
**installation access token**: minted from the App's private key, narrowed to the
one repo being read and to `contents: read` + `metadata: read`, cached, and
replaced before it expires (installation tokens live one hour).

  GITHUB_APP_ID                 the App's numeric id
  GITHUB_APP_PRIVATE_KEY_FILE   its private key (PEM), e.g. a Docker secret at
                                /run/secrets/ontorag_github_app_key
  GITHUB_APP_PRIVATE_KEY        the PEM itself (prefer the file)
  GITHUB_APP_INSTALLATION_ID    optional: pin one installation; by default it is
                                discovered per repo (GET /repos/{owner}/{repo}/installation)
  GITHUB_API_URL                default https://api.github.com (a fake in tests)

How a repo is read:

  1. The App's JWT (RS256, `iss` = app id, 9 minutes) asks which installation
     covers `<owner>/<repo>`. No installation (404): the App does not see the repo;
     the server falls back to GITHUB_TOKEN if one is set, else to anonymous access,
     which reads public repos only.
  2. `POST /app/installations/{id}/access_tokens` with `repositories: [repo]` and
     `permissions: {contents: read, metadata: read}` mints the token.
  3. The token is kept until 10 minutes before its `expires_at`, then a new one is
     minted. :class:`InstallationToken` is what Mirage holds: its value is read on
     every request, so a refreshed token is used at once, and the dataset never
     has to be reopened.

Nothing here is logged: neither the key, the JWT nor a token.
"""
import asyncio
import json
import os
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime

from pydantic import SecretStr

API = "https://api.github.com"
API_VERSION = "2022-11-28"
PERMISSIONS = {"contents": "read", "metadata": "read"}
REFRESH_MARGIN = 600      # seconds before expiry a token is replaced
JWT_LIFETIME = 540        # GitHub allows at most 10 minutes


def token_from_env(env=None):
    """A plain token (a user's OAuth token, or a personal access token) for private repos:
    ``GITHUB_TOKEN``, else the file ``GITHUB_TOKEN_FILE`` names (a Docker secret, e.g.
    /run/secrets/ontorag_github_token). Surrounding whitespace is dropped; empty, a missing
    file, or the literal ``none`` (a placeholder secret) is no token."""
    e = os.environ if env is None else env
    tok = (e.get("GITHUB_TOKEN") or "").strip()
    path = (e.get("GITHUB_TOKEN_FILE") or "").strip()
    if not tok and path and os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            tok = f.read().strip()
    return None if not tok or tok.lower() == "none" else tok


class GitHubAppError(RuntimeError):
    pass


class NotInstalled(GitHubAppError):
    """The App has no installation that covers the repo."""


def _expiry(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


class GitHubApp:
    def __init__(self, app_id, private_key, api=API, installation_id=None, clock=time.time,
                 refresh_margin=REFRESH_MARGIN, opener=None):
        if not app_id or not private_key:
            raise GitHubAppError("a GitHub App needs its id and its private key")
        self.app_id = str(app_id).strip()
        self._key = private_key
        self.api = (api or API).rstrip("/")
        self.installation_id = str(installation_id).strip() if installation_id else None
        self.clock = clock
        self.margin = refresh_margin
        self._open = opener or urllib.request.urlopen
        self._lock = threading.Lock()
        self._installations = {}   # "owner/repo" -> installation id
        self._tokens = {}          # "owner/repo" -> (token, expires_at)

    @classmethod
    def from_env(cls, env=None):
        """The App configured in the environment, or None when GITHUB_APP_ID is unset."""
        e = os.environ if env is None else env
        app_id = (e.get("GITHUB_APP_ID") or "").strip()
        if not app_id:
            return None
        key = e.get("GITHUB_APP_PRIVATE_KEY") or ""
        path = e.get("GITHUB_APP_PRIVATE_KEY_FILE")
        if not key and path:
            with open(path, encoding="utf-8") as f:
                key = f.read()
        if not key.strip():
            raise GitHubAppError("GITHUB_APP_ID is set but its private key is not "
                                 "(GITHUB_APP_PRIVATE_KEY_FILE or GITHUB_APP_PRIVATE_KEY)")
        return cls(app_id, key, api=e.get("GITHUB_API_URL") or API,
                   installation_id=e.get("GITHUB_APP_INSTALLATION_ID") or None)

    # ---------------------------------------------------------------- HTTP
    def _call(self, method, path, bearer, body=None):
        req = urllib.request.Request(
            self.api + path, method=method,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Authorization": "Bearer " + bearer, "Accept": "application/vnd.github+json",
                     "X-GitHub-Api-Version": API_VERSION, "User-Agent": "ontorag-mcp",
                     **({"Content-Type": "application/json"} if body is not None else {})})
        try:
            with self._open(req, timeout=20) as r:
                return r.status, json.loads(r.read().decode() or "null")
        except urllib.error.HTTPError as err:
            try:
                detail = json.loads(err.read().decode() or "null")
            except ValueError:
                detail = None
            return err.code, detail

    def app_jwt(self):
        import jwt  # PyJWT[crypto]
        now = int(self.clock())
        return jwt.encode({"iat": now - 60, "exp": now + JWT_LIFETIME, "iss": self.app_id},
                          self._key, algorithm="RS256")

    # ---------------------------------------------------------------- tokens
    def installation_for(self, owner, repo):
        slug = "%s/%s" % (owner, repo)
        if self.installation_id:
            return self.installation_id
        if slug not in self._installations:
            status, body = self._call("GET", "/repos/%s/%s/installation" % (owner, repo), self.app_jwt())
            if status == 404:
                raise NotInstalled("the GitHub App is not installed on %s" % slug)
            if status != 200 or not isinstance(body, dict) or not body.get("id"):
                raise GitHubAppError("GitHub answered %s looking for the App's installation on %s"
                                     % (status, slug))
            self._installations[slug] = str(body["id"])
        return self._installations[slug]

    def token(self, owner, repo):
        """A valid installation token for ``owner/repo`` (cached; renewed near expiry)."""
        slug = "%s/%s" % (owner, repo)
        with self._lock:
            cur = self._tokens.get(slug)
            if cur and cur[1] - self.clock() > self.margin:
                return cur[0]
            inst = self.installation_for(owner, repo)
            status, body = self._call("POST", "/app/installations/%s/access_tokens" % inst,
                                      self.app_jwt(), {"repositories": [repo], "permissions": PERMISSIONS})
            if status == 404 or status == 422:
                # the installation no longer covers the repo (or is gone): look it up again next time
                self._installations.pop(slug, None)
                raise NotInstalled("the GitHub App's installation does not cover %s (%s)" % (slug, status))
            if status != 201 or not isinstance(body, dict) or not body.get("token"):
                raise GitHubAppError("GitHub answered %s minting a token for %s" % (status, slug))
            granted = body.get("permissions") or {}
            extra = {k: v for k, v in granted.items() if k not in PERMISSIONS or v != "read"}
            if extra:
                raise GitHubAppError("the installation token came with more than read access to "
                                     "contents and metadata: %s; give the App only those" % sorted(extra))
            self._tokens[slug] = (body["token"], _expiry(body["expires_at"]))
            return body["token"]

    def expires_at(self, owner, repo):
        cur = self._tokens.get("%s/%s" % (owner, repo))
        return cur[1] if cur else None

    async def refresh(self, owner, repo):
        """Make sure the cached token outlives the next few minutes (off the event loop)."""
        return await asyncio.to_thread(self.token, owner, repo)


class InstallationToken(SecretStr):
    """What Mirage's GitHubConfig holds instead of a fixed token: each request reads the
    App's current token for the repo. Prefer :meth:`GitHubApp.refresh` before a read (it
    runs off the event loop); this falls back to minting in place if none is cached."""

    def __init__(self, app, owner, repo):
        super().__init__("")
        self._app, self._owner, self._repo = app, owner, repo

    def get_secret_value(self):
        return self._app.token(self._owner, self._repo)

    def __repr__(self):
        return "InstallationToken('**********')"
