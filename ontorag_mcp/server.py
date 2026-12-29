"""
OntoRAG MCP server — a generic RAG service over any OntoRAG GitHub-as-storage
dataset, addressed by `<org>/<repo>`.

Datasets are read through **Mirage's GitHub resource** (mirage-ai): the repo is
surfaced as a read-only virtual disk and the dataset files are read from it — no
clone. Query embeddings use the same provider/model the dataset declares, so
retrieval is consistent with how the dataset was built.

Transport: HTTP (streamable-http) by default — MCP at http://<host>:<port>/mcp.

Env:
  ONTORAG_DEFAULT_REPO   default "<org>/<repo>" (or local path) so tools can omit `repo`
  ONTORAG_REF            git ref for GitHub-backed datasets (default: the repo's default branch)
  OLLAMA_URL             embedding server (default http://localhost:11434)
  GITHUB_TOKEN           token for Mirage's GitHub resource (private repos); or
  GITHUB_TOKEN_FILE      a file holding it (a Docker secret); "none" is no token
  GITHUB_APP_ID, GITHUB_APP_PRIVATE_KEY_FILE
                         a GitHub App instead: installation tokens per repo, read-only,
                         renewed before expiry (github_app.py); GITHUB_APP_INSTALLATION_ID
                         pins one installation, GITHUB_API_URL another API root
  ONTORAG_MAX_DATASETS   keep at most this many datasets loaded (least recently used
                         goes first; 0 = no limit)
  ONTORAG_TRANSPORT      "streamable-http" (default) | "sse" | "stdio"
  ONTORAG_HOST / PORT    bind for http transports (default 0.0.0.0:8765)
  ONTORAG_ENTITY_ALIASES "off" leaves `aliases` and `sameAs` out of search_entities rows
                         (and the normalised `sameAs` out of get_entity); default on
  ONTORAG_ALLOWED_HOSTS  comma-separated Host header values the MCP SDK's DNS-rebinding
                         protection accepts (e.g. "ontorag:8765,ontorag" when another
                         service calls it by its Docker service name); unset = SDK default
"""
import asyncio
import os
import re
from collections import OrderedDict

from mcp.server.fastmcp import FastMCP

from .github_app import GitHubApp, token_from_env
from .store import Dataset, resolve_source

DEFAULT_REPO = os.environ.get("ONTORAG_DEFAULT_REPO", "").strip()
DEFAULT_REF = os.environ.get("ONTORAG_REF") or None
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
GITHUB_TOKEN = token_from_env()
GITHUB_APP = GitHubApp.from_env()
GITHUB_API_URL = (os.environ.get("GITHUB_API_URL") or "").rstrip("/") or None
MAX_DATASETS = int(os.environ.get("ONTORAG_MAX_DATASETS", "0") or 0)
# "vector" (dense, needs the dataset's embeddings + embedder), "ontology"
# (embedding-free: entity-graph + lexical/BM25; no vectors loaded), or "auto".
RETRIEVAL = os.environ.get("ONTORAG_RETRIEVAL", "vector").strip()
# When set, ontology-mode datasets are materialized into Redis (24 h TTL) and
# queried from there — no per-instance load (serverless-friendly).
REDIS_URL = os.environ.get("REDIS_URL") or None
REDIS_TTL = int(os.environ.get("ONTORAG_REDIS_TTL", str(24 * 3600)))

# Stateless HTTP (no session persistence, JSON responses) is required for
# serverless/per-request invocation (Vercel). Local `mcp.run` works either way.
STATELESS = os.environ.get("ONTORAG_STATELESS", "").lower() in ("1", "true", "yes")
mcp = FastMCP("ontorag", stateless_http=STATELESS, json_response=STATELESS)
_loaded = OrderedDict()   # key ("spec" or "spec@ref") -> Dataset | RedisDataset, most recent last
_sources = {}             # key -> its source (re-authorized before every use)
_lock = asyncio.Lock()
_redis = None


def _use_redis():
    return bool(REDIS_URL) and RETRIEVAL in ("ontology", "hybrid")


def _source(spec, ref):
    return resolve_source(spec, ref=ref or DEFAULT_REF, token=GITHUB_TOKEN, app=GITHUB_APP,
                          base_url=GITHUB_API_URL)


def _keep(key, ds, src):
    _loaded[key] = ds
    _loaded.move_to_end(key)
    _sources[key] = src
    while MAX_DATASETS and len(_loaded) > MAX_DATASETS:
        old, _ = _loaded.popitem(last=False)
        _sources.pop(old, None)


async def _open(src, key, mode):
    authorize = getattr(src, "authorize", None)
    if authorize:
        await authorize()
    if REDIS_URL and mode in ("ontology", "hybrid"):
        global _redis
        from . import redis_store
        if _redis is None:
            _redis = redis_store.client(REDIS_URL)
        # cheap: no data load — populated lazily in Redis with 24 h TTL
        return redis_store.RedisDataset(_redis, key, src, ttl=REDIS_TTL, mode=mode, ollama_url=OLLAMA_URL)
    return await Dataset.from_source(src, ollama_url=OLLAMA_URL, retrieval=mode)


async def _get(repo, ref=""):
    spec = (repo or DEFAULT_REPO).strip()
    if not spec:
        raise ValueError("No dataset specified. Pass repo='<org>/<repo>' "
                         "or set ONTORAG_DEFAULT_REPO.")
    if ref and (not re.fullmatch(r"[A-Za-z0-9._/-]{1,100}", ref) or ".." in ref):
        raise ValueError("ref must be a branch or tag name, got %r" % ref)
    key = spec + ("@" + ref if ref else "")
    if key not in _loaded:
        async with _lock:
            if key not in _loaded:
                src = _source(spec, ref)
                _keep(key, await _open(src, key, RETRIEVAL), src)
    else:
        _loaded.move_to_end(key)
        authorize = getattr(_sources.get(key), "authorize", None)
        if authorize:
            await authorize()   # a Redis-backed dataset reads its source again on a cache miss
    return _loaded[key]


async def _result(x):
    return await x if asyncio.iscoroutine(x) else x


# Every retrieval tool takes an optional pack scope (see store.resolve_scope):
#   scope                list of pack ids (the dataset's composition registry keys /
#                        chunk `doc` values); omitted = the whole dataset
#   close_over_requires  also include packs the given ones require (composition);
#                        leave False for access control


@mcp.tool()
async def list_datasets() -> dict:
    """List datasets currently loaded into this server, plus the configured default."""
    return {"default": DEFAULT_REPO or None, "backend": "redis" if _use_redis() else "memory",
            "loaded": {spec: await _result(ds.info()) for spec, ds in _loaded.items()}}


@mcp.tool()
async def load_dataset(repo: str, ref: str = "", retrieval: str = "") -> dict:
    """Load an OntoRAG dataset by '<org>/<repo>' (read via Mirage's GitHub resource)
    or a local path, and return its manifest summary. `ref` selects a branch/tag.
    `retrieval` overrides the mode: 'vector' (dense embeddings), 'ontology'
    (embedding-free entity-graph + lexical), 'hybrid', 'entity' (nearest entity
    descriptions, then their chunks — for questions that describe a thing without
    naming it), 'fused' (ontology + entity, rank fusion; best recall when the
    dataset has entity vectors), or 'auto'."""
    spec = repo.strip()
    key = spec + ("@" + ref if ref else "")
    src = _source(spec, ref)
    _keep(key, await _open(src, key, retrieval or RETRIEVAL), src)
    return await _result(_loaded[key].info())


@mcp.tool()
async def search(query: str, repo: str = "", k: int = 6, scope: list[str] | None = None,
                 close_over_requires: bool = False, ref: str = "") -> list:
    """Semantic search: top-k most relevant chunks (text, heading path, similarity
    score, and the ontology entities each chunk mentions).
    `scope` limits results to the given packs plus the shared spine;
    `close_over_requires` also adds the packs they depend on (composition, not access).
    `ref` reads that branch or tag of the dataset repo (default ONTORAG_REF)."""
    return await _result((await _get(repo, ref)).search(
        query, k=k, scope=scope, close_over_requires=close_over_requires))


@mcp.tool()
async def answer(query: str, repo: str = "", k: int = 6, expand: int = 3,
                 scope: list[str] | None = None, close_over_requires: bool = False,
                 ref: str = "") -> dict:
    """Graph-aware RAG retrieval. Returns a grounded, cited context bundle
    (ontology_facts + passages) for you to compose the final answer from — cite
    passages by their `cite` id. `expand` pulls in sibling chunks sharing the same
    ontology entities as the top hits.
    `scope` limits results to the given packs plus the shared spine;
    `close_over_requires` also adds the packs they depend on (composition, not access).
    `ref` reads that branch or tag of the dataset repo (default ONTORAG_REF)."""
    return await _result((await _get(repo, ref)).answer(
        query, k=k, expand=expand, scope=scope, close_over_requires=close_over_requires))


@mcp.tool()
async def search_entities(query: str, repo: str = "", limit: int = 20,
                          scope: list[str] | None = None, close_over_requires: bool = False,
                          ref: str = "") -> list:
    """Find ontology entities (Characters, Spells, Houses, Covenants, Creatures,
    concepts, …) whose name/alias/summary matches `query`, ranked by chunk references.
    Each row: iri, label, types, tags, summary, linked_chunks, and the entity's other
    names (`aliases`: rdfs:label variants, skos:altLabel) and `sameAs` (owl:sameAs IRIs
    the dataset gives), both lists (left out when ONTORAG_ENTITY_ALIASES=off).
    `scope` limits results to the given packs plus the shared spine;
    `close_over_requires` also adds the packs they depend on (composition, not access).
    `ref` reads that branch or tag of the dataset repo (default ONTORAG_REF)."""
    return await _result((await _get(repo, ref)).search_entities(
        query, limit=limit, scope=scope, close_over_requires=close_over_requires))


@mcp.tool()
async def get_entity(name_or_iri: str, repo: str = "", scope: list[str] | None = None,
                     close_over_requires: bool = False, ref: str = "") -> dict:
    """Look up one ontology entity by IRI or name/alias: its type, tags, aliases,
    description, `sameAs` (owl:sameAs IRIs, a list), and how many chunks reference it.
    `scope` limits results to the given packs plus the shared spine;
    `close_over_requires` also adds the packs they depend on (composition, not access).
    `ref` reads that branch or tag of the dataset repo (default ONTORAG_REF)."""
    e = await _result((await _get(repo, ref)).get_entity(
        name_or_iri, scope=scope, close_over_requires=close_over_requires))
    return e or {"error": "entity not found: %s" % name_or_iri}


@mcp.tool()
async def entity_chunks(name_or_iri: str, repo: str = "", k: int = 8,
                        scope: list[str] | None = None, close_over_requires: bool = False,
                        ref: str = "") -> list:
    """Graph-grounded retrieval: chunks explicitly linked to a given ontology
    entity (no vector search) — read everything the corpus says about a specific
    Character, Spell, House, etc.
    `scope` limits results to the given packs plus the shared spine;
    `close_over_requires` also adds the packs they depend on (composition, not access).
    `ref` reads that branch or tag of the dataset repo (default ONTORAG_REF)."""
    return await _result((await _get(repo, ref)).entity_chunks(
        name_or_iri, k=k, scope=scope, close_over_requires=close_over_requires))


def build_asgi():
    """Return the stateless streamable-http MCP app (endpoint at /mcp) for
    serverless hosts like Vercel. Requires ONTORAG_STATELESS=1 at import time."""
    return mcp.streamable_http_app()


def main():
    transport = os.environ.get("ONTORAG_TRANSPORT", "streamable-http")
    if transport in ("streamable-http", "sse"):
        mcp.settings.host = os.environ.get("ONTORAG_HOST", "0.0.0.0")
        mcp.settings.port = int(os.environ.get("ONTORAG_PORT", "8765"))
        hosts = [h.strip() for h in os.environ.get("ONTORAG_ALLOWED_HOSTS", "").split(",") if h.strip()]
        if hosts:
            # The SDK's DNS-rebinding protection only accepts localhost by default, so a call by a
            # Docker service name ("ontorag:8765") gets 421 Misdirected Request. Keep the
            # protection on and allow the names this deployment is reached by.
            from mcp.server.transport_security import TransportSecuritySettings
            mcp.settings.transport_security = TransportSecuritySettings(
                enable_dns_rebinding_protection=True, allowed_hosts=hosts, allowed_origins=[])
    mcp.run(transport=transport)


if __name__ == "__main__":
    main()
