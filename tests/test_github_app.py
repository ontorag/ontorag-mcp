"""The GitHub App path: installation tokens minted from the App's key, narrowed to one repo and
read-only, renewed before expiry, and Mirage reading a private dataset repo with them. Against a
fake GitHub (tests/fake_github.py) and an invented dataset (tests/fixtures/lantern-dataset).

    uv run --python 3.12 --with pytest --with pytest-asyncio --with numpy --with redis \
        --with "mcp>=1.6,<2" --with mirage-ai --with "PyJWT[crypto]" pytest tests/test_github_app.py
"""
import asyncio
import sys
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

sys.path.insert(0, str(Path(__file__).parent))
from fake_github import FakeGitHub  # noqa: E402

from ontorag_mcp import server  # noqa: E402
from ontorag_mcp.github_app import (GitHubApp, GitHubAppError, InstallationToken,  # noqa: E402
                                    NotInstalled, token_from_env)

DATASET = Path(__file__).parent / "fixtures" / "lantern-dataset"
APP_ID = "424242"


def _key():
    k = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    priv = k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                           serialization.NoEncryption()).decode()
    pub = k.public_key().public_bytes(serialization.Encoding.PEM,
                                      serialization.PublicFormat.SubjectPublicKeyInfo)
    return priv, pub


PRIV, PUB = _key()


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def gh():
    clock = Clock()
    g = FakeGitHub(APP_ID, PUB, token_ttl=3600, clock=clock).start()
    g.clock_ = clock
    g.add_repo("lantern-gm/tome-index", DATASET, private=True, installation=7)
    g.add_repo("lantern-gm/other-private", DATASET, private=True, installation=None)
    g.add_repo("open-org/open-index", DATASET, private=False, installation=None)
    yield g
    g.stop()


def _app(gh, **kw):
    return GitHubApp(APP_ID, PRIV, api=gh.url, clock=gh.clock_, **kw)


def test_from_env_reads_the_key_file(tmp_path):
    assert GitHubApp.from_env({}) is None
    f = tmp_path / "key.pem"
    f.write_text(PRIV)
    app = GitHubApp.from_env({"GITHUB_APP_ID": APP_ID, "GITHUB_APP_PRIVATE_KEY_FILE": str(f),
                              "GITHUB_API_URL": "http://gh.test"})
    assert app.app_id == APP_ID and app.api == "http://gh.test"
    with pytest.raises(GitHubAppError):
        GitHubApp.from_env({"GITHUB_APP_ID": APP_ID})


def test_installation_is_discovered_and_the_token_is_narrow(gh):
    app = _app(gh)
    tok = app.token("lantern-gm", "tome-index")
    assert tok.startswith("ghs_")
    t = gh.tokens[tok]
    assert t["installation"] == 7 and t["repos"] == {"lantern-gm/tome-index"}
    # discovery and minting were done with the App's JWT, nothing else
    assert ("GET", "/repos/lantern-gm/tome-index/installation", "jwt") in gh.calls
    assert ("POST", "/app/installations/7/access_tokens", "jwt") in gh.calls
    # cached: a second call mints nothing
    n = len(gh.calls)
    assert app.token("lantern-gm", "tome-index") == tok and len(gh.calls) == n


def test_token_is_renewed_before_it_expires(gh):
    app = _app(gh)
    first = app.token("lantern-gm", "tome-index")
    gh.clock_.t += 3600 - 900          # 15 minutes left: still fine
    assert app.token("lantern-gm", "tome-index") == first
    gh.clock_.t += 400                 # under 10 minutes left: a new one
    second = app.token("lantern-gm", "tome-index")
    assert second != first and gh.tokens[second]["expires"] > gh.clock_.t + 3000
    # what Mirage holds reads the current one on every request
    held = InstallationToken(app, "lantern-gm", "tome-index")
    assert held.get_secret_value() == second
    gh.clock_.t += 3600
    assert held.get_secret_value() not in (first, second)
    assert "ghs_" not in repr(held)


def test_not_installed_and_too_broad_are_refused(gh):
    app = _app(gh)
    with pytest.raises(NotInstalled):
        app.token("lantern-gm", "other-private")
    wide = FakeGitHub(APP_ID, PUB, grant={"contents": "write", "metadata": "read"}).start()
    try:
        wide.add_repo("lantern-gm/tome-index", DATASET, private=True, installation=7)
        with pytest.raises(GitHubAppError, match="more than read access"):
            GitHubApp(APP_ID, PRIV, api=wide.url).token("lantern-gm", "tome-index")
    finally:
        wide.stop()


def test_a_wrong_key_is_not_an_app(gh):
    other, _ = _key()
    with pytest.raises(GitHubAppError):
        GitHubApp(APP_ID, other, api=gh.url).token("lantern-gm", "tome-index")


@pytest.fixture
def mcp_server(gh, monkeypatch):
    monkeypatch.setattr(server, "GITHUB_APP", _app(gh))
    monkeypatch.setattr(server, "GITHUB_API_URL", gh.url)
    monkeypatch.setattr(server, "GITHUB_TOKEN", None)
    monkeypatch.setattr(server, "RETRIEVAL", "ontology")
    monkeypatch.setattr(server, "REDIS_URL", None)
    monkeypatch.setattr(server, "DEFAULT_REF", None)
    server._loaded.clear()
    server._sources.clear()
    yield server
    server._loaded.clear()
    server._sources.clear()


def test_mirage_reads_a_private_repo_with_the_app(gh, mcp_server):
    hits = asyncio.run(mcp_server.search("wax seal lantern guild", repo="lantern-gm/tome-index", k=5,
                                         scope=["tome-of-lost-lanterns"]))
    assert hits and {h["doc"] for h in hits} == {"tome-of-lost-lanterns"}
    reads = [c for c in gh.calls if c[1].startswith("/repos/lantern-gm/tome-index/git/")]
    assert reads and all(kind == "token" for _, _, kind in reads)
    # the other pack only when it is in scope; never the whole dataset by accident
    both = asyncio.run(mcp_server.search("wax seal", repo="lantern-gm/tome-index", k=5,
                                         scope=["tome-of-lost-lanterns", "fen-deeps-almanac"]))
    assert {h["doc"] for h in both} == {"tome-of-lost-lanterns", "fen-deeps-almanac"}


def test_ref_is_part_of_the_key_and_validated(gh, mcp_server):
    asyncio.run(mcp_server.search("wax", repo="lantern-gm/tome-index", scope=["fen-deeps-almanac"], ref="main"))
    assert "lantern-gm/tome-index@main" in mcp_server._loaded
    with pytest.raises(ValueError):
        asyncio.run(mcp_server.search("wax", repo="lantern-gm/tome-index", scope=[], ref="../x"))


def test_a_repo_the_app_cannot_see_is_not_read(gh, mcp_server):
    with pytest.raises(NotInstalled):
        asyncio.run(mcp_server.search("wax", repo="lantern-gm/other-private", scope=["tome-of-lost-lanterns"]))
    assert not any(c[1].startswith("/repos/lantern-gm/other-private/git/") for c in gh.calls)


def test_least_recently_used_dataset_goes_first(gh, mcp_server, monkeypatch):
    monkeypatch.setattr(mcp_server, "MAX_DATASETS", 1)
    asyncio.run(mcp_server.search("wax", repo="lantern-gm/tome-index", scope=[]))
    asyncio.run(mcp_server.search("wax", repo="lantern-gm/tome-index", scope=[], ref="main"))
    assert list(mcp_server._loaded) == ["lantern-gm/tome-index@main"]


# ---------------------------------------------------------------- a plain token (GITHUB_TOKEN_FILE)


def test_the_token_comes_from_the_env_or_its_file(tmp_path):
    f = tmp_path / "ontorag_github_token"
    f.write_text("gho_from-the-file\n")
    assert token_from_env({}) is None
    assert token_from_env({"GITHUB_TOKEN_FILE": str(f)}) == "gho_from-the-file"
    assert token_from_env({"GITHUB_TOKEN": "gho_env", "GITHUB_TOKEN_FILE": str(f)}) == "gho_env"
    assert token_from_env({"GITHUB_TOKEN_FILE": str(tmp_path / "missing")}) is None
    f.write_text("none\n")  # a placeholder secret
    assert token_from_env({"GITHUB_TOKEN_FILE": str(f)}) is None


def test_mirage_reads_a_private_repo_with_a_token_file(gh, tmp_path, monkeypatch):
    # a user's OAuth token: it reads every private repo the user can read, no installation
    gh.tokens["gho_user-token"] = {"repos": ["lantern-gm/other-private"], "expires": float("inf")}
    f = tmp_path / "ontorag_github_token"
    f.write_text("gho_user-token\n")
    monkeypatch.setattr(server, "GITHUB_APP", None)
    monkeypatch.setattr(server, "GITHUB_TOKEN", token_from_env({"GITHUB_TOKEN_FILE": str(f)}))
    monkeypatch.setattr(server, "GITHUB_API_URL", gh.url)
    monkeypatch.setattr(server, "RETRIEVAL", "ontology")
    monkeypatch.setattr(server, "REDIS_URL", None)
    monkeypatch.setattr(server, "DEFAULT_REF", None)
    server._loaded.clear()
    server._sources.clear()
    try:
        hits = asyncio.run(server.search("wax seal lantern guild", repo="lantern-gm/other-private",
                                         k=5, scope=["tome-of-lost-lanterns"]))
        assert hits and {h["doc"] for h in hits} == {"tome-of-lost-lanterns"}
        reads = [c for c in gh.calls if c[1].startswith("/repos/lantern-gm/other-private/git/")]
        assert reads and all(kind == "token" for _, _, kind in reads)
        assert not any(kind == "jwt" for _, _, kind in gh.calls)  # no App involved
    finally:
        server._loaded.clear()
        server._sources.clear()
