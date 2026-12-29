"""
Dataset loading + retrieval for the OntoRAG MCP server.

A *dataset* is any repo in the OntoRAG "GitHub-as-storage" layout (root
manifest.json + ontology/ + content/chunks + embeddings/vectors). Files are read
through a **Source**:

  * MirageGitHubSource — mounts the repo via mirage-ai's GitHub resource and reads
    files as if from a local disk (no clone; GitHub data surfaced as a VFS).
  * LocalSource       — a directory on disk (local dev / a Mirage FUSE mount).

Retrieval is in-memory after load; query embeddings use the SAME provider/model
the dataset declares in embeddings/config.json.
"""
import glob as _glob
import hashlib
import json
import math
import os
import re

import numpy as np


def _norm_name(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", re.sub(r"^the\s+", "", s.lower()))).strip()


# search_entities rows carry the entity's other names and the IRIs a dataset says are the same
# thing, so a client can join entities across datasets without relying on names alone.
# ONTORAG_ENTITY_ALIASES=off returns the rows as before (iri, label, types, tags, summary,
# linked_chunks).
ENTITY_ALIASES = os.environ.get("ONTORAG_ENTITY_ALIASES", "on").strip().lower() not in ("off", "0", "false", "no")

# Where an entity index row may put owl:sameAs (OntoRAG's entity index has `aliases`, which the
# builders fill from rdfs:label and skos:altLabel; sameAs is read under any of these keys).
SAME_AS_KEYS = ("sameAs", "same_as", "owl:sameAs", "http://www.w3.org/2002/07/owl#sameAs", "schema:sameAs")


def entity_aliases(e):
    """The entity's other names: its `aliases` (rdfs:label variants, skos:altLabel), without
    repeats and without the label itself."""
    label = (e.get("label") or "").strip()
    out, seen = [], {label.casefold()}
    for a in e.get("aliases") or []:
        a = (a or "").strip() if isinstance(a, str) else ""
        if a and a.casefold() not in seen:
            seen.add(a.casefold())
            out.append(a)
    return out


def entity_same_as(e):
    """The IRIs the dataset says are the same thing as this entity (owl:sameAs), as strings."""
    out = []
    for key in SAME_AS_KEYS:
        v = e.get(key)
        for x in v if isinstance(v, list) else [v] if v else []:
            iri = (x.get("@id") or x.get("iri")) if isinstance(x, dict) else x
            if isinstance(iri, str) and iri.startswith(("http://", "https://")) and iri != e.get("iri"):
                out.append(iri)
    return list(dict.fromkeys(out))


def entity_row(e, linked_chunks):
    """One search_entities row. The first six fields are the original response; `aliases` and
    `sameAs` were added (always lists) unless ONTORAG_ENTITY_ALIASES=off."""
    row = {"iri": e["iri"], "label": e["label"], "types": e.get("types", []),
           "tags": e.get("tags", []), "summary": e.get("summary", ""),
           "linked_chunks": linked_chunks}
    if ENTITY_ALIASES:
        row["aliases"] = entity_aliases(e)
        row["sameAs"] = entity_same_as(e)
    return row


def entity_record(e, linked_chunks):
    """get_entity's record: everything the index keeps (aliases as the dataset gives them),
    plus `linked_chunks` and, unless switched off, a normalised `sameAs`."""
    out = dict(e)
    out["linked_chunks"] = linked_chunks
    if ENTITY_ALIASES:
        out["sameAs"] = entity_same_as(e)
    return out


def _shq(s):
    return "'" + s.replace("'", "'\\''") + "'"


# --------------------------------------------------------------------------- #
#  Sources (async file access)
# --------------------------------------------------------------------------- #

class LocalSource:
    """Read dataset files from a local directory."""
    def __init__(self, root):
        self.root = root

    async def read_text(self, rel):
        with open(os.path.join(self.root, rel), encoding="utf-8") as f:
            return f.read()

    async def glob(self, rel_glob):
        return sorted(os.path.relpath(p, self.root)
                      for p in _glob.glob(os.path.join(self.root, rel_glob)))

    def describe(self):
        return self.root


class MirageGitHubSource:
    """Read dataset files from a GitHub repo via mirage-ai's GitHub resource,
    surfaced as a read-only virtual disk mounted at /d.

    Authentication, in order: a GitHub App (``app``: an installation token for this
    repo, renewed before it expires, see github_app.py), else ``token`` (or
    GITHUB_TOKEN / GITHUB_TOKEN_FILE). ``base_url`` points Mirage at another API root (a fake in tests)."""
    def __init__(self, owner, repo, ref=None, token=None, app=None, base_url=None):
        from mirage import MountMode, Workspace
        from mirage.resource.github import GitHubConfig, GitHubResource
        # no ref: Mirage follows the repo's default branch (main, master, ...)
        self.owner, self.repo, self.ref = owner, repo, ref or None
        self.app = app
        if app is not None:
            from .github_app import InstallationToken
            secret = InstallationToken(app, owner, repo)
        else:
            from .github_app import token_from_env
            secret = token or token_from_env() or ""
        res = GitHubResource(config=GitHubConfig(token=secret, base_url=base_url),
                             owner=owner, repo=repo, ref=self.ref)
        self.ws = Workspace({"/d": res}, mode=MountMode.READ)

    async def authorize(self):
        """Mint (or renew) the App's token off the event loop before reading."""
        if self.app is not None:
            await self.app.refresh(self.owner, self.repo)

    async def _sh(self, cmd):
        r = await self.ws.execute(cmd)
        return await r.stdout_str()

    async def read_text(self, rel, win=1900):
        # Mirage's shell caps stdout at ~2000 lines, so page large files with
        # tail+head windows (the file is intact server-side) and reassemble.
        full = _shq("/d/" + rel)
        parts, start = [], 1
        while True:
            chunk = await self._sh("tail -n +%d %s | head -n %d" % (start, full, win))
            if not chunk:
                break
            parts.append(chunk)
            if chunk.count("\n") < win:
                break
            start += win
        return "".join(parts)

    async def glob(self, rel_glob):
        d, pat = os.path.split(rel_glob)
        out = await self._sh("find %s -name %s -type f" % (_shq("/d/" + d), _shq(pat)))
        rels = [p[len("/d/"):] for p in out.split() if p.startswith("/d/")]
        return sorted(rels)

    def describe(self):
        return "github:%s/%s@%s" % (self.owner, self.repo, self.ref or "default")


def resolve_source(spec, ref=None, token=None, app=None, base_url=None):
    """Local path with a manifest -> LocalSource; '<org>/<repo>' -> MirageGitHubSource."""
    spec = spec.strip()
    if os.path.isdir(spec) and os.path.exists(os.path.join(spec, "manifest.json")):
        return LocalSource(spec)
    slug = spec.strip("/")
    if slug.count("/") != 1 or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", slug):
        raise ValueError("dataset must be '<org>/<repo>' or a local path, got %r" % spec)
    owner, repo = slug.split("/", 1)
    return MirageGitHubSource(owner, repo, ref=ref, token=token, app=app, base_url=base_url)


# --------------------------------------------------------------------------- #
#  Query embedding (mirrors the dataset's declared provider)
# --------------------------------------------------------------------------- #

def _l2(v):
    n = float(np.linalg.norm(v))
    return v / n if n else v


def _embed_ollama(text, model, url):
    import urllib.request
    payload = json.dumps({"model": model, "prompt": text}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/api/embeddings", data=payload,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read().decode())
    return _l2(np.asarray(data["embedding"], dtype=np.float32))


def _embed_hashed(text, dim):
    toks = re.findall(r"[a-z0-9]+", text.lower())
    grams = toks + [toks[i] + "_" + toks[i + 1] for i in range(len(toks) - 1)]
    counts = {}
    for t in grams:
        counts[t] = counts.get(t, 0) + 1
    vec = np.zeros(dim, dtype=np.float32)
    for t, c in counts.items():
        h = hashlib.md5(t.encode()).digest()
        idx = int.from_bytes(h[:4], "big") % dim
        sign = 1.0 if (h[4] & 1) else -1.0
        vec[idx] += sign * (1.0 + math.log(c))
    return _l2(vec)


# --------------------------------------------------------------------------- #
#  Embedding-free retrieval helpers (ontology + lexical)
# --------------------------------------------------------------------------- #

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text):
    return _TOKEN_RE.findall(text.lower())


_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def build_alias_matcher(entities, linkable_iris):
    """Alias tables for detecting entity mentions in a query. Multi-word aliases
    match case-insensitively; single-word aliases exact-case. Matching (see
    match_aliases) is leftmost-longest and non-overlapping — the semantics of a
    longest-first regex alternation — by looking up token-aligned spans, which stays
    fast with tens of thousands of aliases (a 30k-way alternation took ~10 s per
    query). Returns (ci, cs, longest)."""
    ci, cs, longest = {}, {}, 1
    for iri in linkable_iris:
        e = entities.get(iri)
        if not e:
            continue
        for a in [e.get("label", "")] + e.get("aliases", []):
            a = (a or "").strip()
            if len(a) < 3:
                continue
            (ci if " " in a else cs).setdefault(a.lower() if " " in a else a, set()).add(iri)
            longest = max(longest, len(_TOKEN_RE.findall(a)))
    return ci, cs, longest


def match_aliases(text, matcher):
    ci, cs, longest = matcher
    spans = [m.span() for m in _TOKEN_RE.finditer(text)]
    hits = set()
    for table, key in ((ci, str.lower), (cs, lambda x: x)):
        if not table:
            continue
        i, n = 0, len(spans)
        while i < n:
            found = None
            for j in range(min(n, i + longest) - 1, i - 1, -1):      # longest first
                iris = table.get(key(text[spans[i][0]:spans[j][1]]))
                if iris:
                    hits.update(iris)
                    found = j
                    break
            i = found + 1 if found is not None else i + 1
    return hits


# --------------------------------------------------------------------------- #
#  Pack scope (https://ontorag.org/provenance/#packs)
# --------------------------------------------------------------------------- #
#
# A scope is a set of pack ids (the dataset's composition registry keys, which
# are also the chunks' `doc`). It is an *access* filter supplied by whoever serves
# the dataset: this server does not decide who may see what, it only guarantees
# that nothing outside the given packs is returned.
#
#   chunk in scope  <=> chunk["doc"] in scope
#   entity in scope <=> attestedIn & scope, or a spine entity (no definedIn)
#
# `close_over_requires` expands the scope over the registry's `requires` DAG,
# which composes a coherent world (core + supplements). It must NOT be used for
# access control: holding a supplement does not grant the core book.

def resolve_scope(scope, registry, close_over_requires=False):
    """None -> no filtering; otherwise a frozenset of pack ids."""
    if scope is None:
        return None
    packs = {p for p in scope if p}
    if close_over_requires:
        todo = list(packs)
        while todo:
            for req in (registry.get(todo.pop()) or {}).get("requires", []) or []:
                if req not in packs:
                    packs.add(req)
                    todo.append(req)
    return frozenset(packs)


def entity_in_scope(e, packs):
    if packs is None:
        return True
    if not e.get("definedIn"):
        return True              # spine: shared vocabulary, visible in every scope
    return bool(packs.intersection(e.get("attestedIn") or ()))


def chunk_in_scope(c, packs):
    return packs is None or c.get("doc") in packs


# --------------------------------------------------------------------------- #
#  Dataset
# --------------------------------------------------------------------------- #

# a chunk's place in its book, when the dataset keeps one (OnToRag 0.1 chunk.schema.json: seq,
# page, page_end, page_label): passed through on every row a chunk makes, so a client can cite
# "p. 3" and keep the book's order; datasets without them give the same rows as before
PLACE_FIELDS = ("seq", "page", "page_end", "page_label")


def chunk_place(c):
    return {f: c[f] for f in PLACE_FIELDS if c.get(f) is not None}


class Dataset:
    def __init__(self, manifest, emb_cfg, entities, chunks, vid_to_vec, ollama_url, origin,
                 retrieval="vector", registry=None, ent_to_vec=None):
        self.manifest = manifest
        self.registry = registry or {}
        self.emb_cfg = emb_cfg or {}
        self.origin = origin
        self.ollama_url = ollama_url
        self.provider = self.emb_cfg.get("provider")
        self.model = self.emb_cfg.get("model")
        self.dim = int(self.emb_cfg.get("dim") or 0)

        self.entities = entities
        self._name_idx = {}
        for iri, e in entities.items():
            for surf in [e.get("label", "")] + e.get("aliases", []):
                self._name_idx.setdefault(_norm_name(surf), iri)

        self.chunks = chunks
        self._ent_chunks = {}
        for cid, c in chunks.items():
            for iri in c.get("entities", []):
                self._ent_chunks.setdefault(iri, []).append(cid)

        # vector index (only when embeddings are used)
        self.ids = [cid for cid in chunks if cid in vid_to_vec]
        self.has_vectors = bool(vid_to_vec)
        self.mat = (np.asarray([vid_to_vec[cid] for cid in self.ids], dtype=np.float32)
                    if self.has_vectors else None)
        self._row_docs = np.asarray([chunks[cid].get("doc", "") for cid in self.ids], dtype=object)

        # entity vector index (embeddings of entity descriptions), for `entity` mode:
        # a question that describes a thing without naming it lands near the thing's
        # description, then retrieval follows the entity's links to its chunks
        ent_to_vec = ent_to_vec or {}
        self.ent_ids = [iri for iri in entities if iri in ent_to_vec and iri in self._ent_chunks]
        self.has_entity_vectors = bool(self.ent_ids)
        self.ent_mat = (np.asarray([ent_to_vec[i] for i in self.ent_ids], dtype=np.float32)
                        if self.has_entity_vectors else None)

        self.retrieval = retrieval if retrieval != "auto" else (
            "vector" if self.has_vectors else "ontology")
        if self.retrieval in ("ontology", "hybrid", "fused"):
            self._build_ontology_index()

    def _build_ontology_index(self):
        # query-time entity matcher over entities actually linked to chunks
        self._qmatch = build_alias_matcher(self.entities, set(self._ent_chunks))
        # lexical statistics for a BM25-lite fallback (df only — light on memory)
        from collections import Counter
        self._df, self._doc_len, self._tf, total = {}, {}, {}, 0
        for cid, c in self.chunks.items():
            toks = _tokenize(c.get("text", ""))
            self._tf[cid] = Counter(toks)          # kept: re-tokenising per query was the hot path
            self._doc_len[cid] = len(toks)
            total += len(toks)
            for t in set(toks):
                self._df[t] = self._df.get(t, 0) + 1
        self._N = max(1, len(self.chunks))
        self._avgdl = (total / self._N) or 1.0
        self._idf_ent = {e: math.log(1 + self._N / len(cs))
                         for e, cs in self._ent_chunks.items()}

    @classmethod
    async def from_source(cls, source, ollama_url="http://localhost:11434", retrieval="vector"):
        async def jsonl(rel):
            txt = await source.read_text(rel)
            return [json.loads(l) for l in txt.splitlines() if l.strip()]

        manifest = json.loads(await source.read_text("manifest.json"))

        emb_cfg = None
        if retrieval != "ontology" and "embeddings" in manifest:
            try:
                emb_cfg = json.loads(await source.read_text(manifest["embeddings"]["config"]))
            except Exception:
                emb_cfg = None

        entities = {e["iri"]: e for e in await jsonl(manifest["ontology"]["entity_index"])}

        chunks = {}
        for rel in await source.glob(manifest["content"]["chunks_glob"]):
            for c in await jsonl(rel):
                chunks[c["id"]] = c

        vid_to_vec = {}
        if retrieval != "ontology" and emb_cfg is not None:
            for rel in await source.glob(manifest["embeddings"]["vectors_glob"]):
                for r in await jsonl(rel):
                    vid_to_vec[r["id"]] = r["vector"]

        registry = {}
        reg_path = (manifest.get("composition") or {}).get("registry")
        if reg_path:
            try:
                registry = json.loads(await source.read_text(reg_path))
            except Exception:
                registry = {}

        ent_to_vec = {}
        ent_glob = (manifest.get("embeddings") or {}).get("entity_vectors_glob")
        if retrieval in ("entity", "fused", "auto") and emb_cfg is not None and ent_glob:
            for rel in await source.glob(ent_glob):
                for r in await jsonl(rel):
                    ent_to_vec[r["id"]] = r["vector"]
        if retrieval in ("entity", "fused") and not ent_to_vec:
            raise ValueError("retrieval '%s' needs embeddings.entity_vectors_glob in the manifest"
                             % retrieval)

        return cls(manifest, emb_cfg, entities, chunks, vid_to_vec, ollama_url,
                   source.describe(), retrieval, registry, ent_to_vec)

    # ---- scope ----
    def scope(self, scope=None, close_over_requires=False):
        return resolve_scope(scope, self.registry, close_over_requires)

    def _scoped_entities(self, iris, packs):
        return {i for i in iris if i in self.entities and entity_in_scope(self.entities[i], packs)}

    def _scoped_chunks(self, cids, packs):
        return [c for c in cids if chunk_in_scope(self.chunks[c], packs)]

    def _dense_top(self, q, k, packs):
        """Top-k rows of the dense index, restricted to in-scope chunks before ranking."""
        rows = (np.arange(len(self.ids)) if packs is None
                else np.flatnonzero(np.isin(self._row_docs, list(packs))))
        if not len(rows):
            return [], None
        scores = np.full(len(self.ids), -np.inf, dtype=np.float32)
        scores[rows] = self.mat[rows] @ q
        k = min(k, len(rows))
        top = rows[np.argpartition(-scores[rows], k - 1)[:k]]
        top = top[np.argsort(-scores[top])]
        return list(top), scores

    # ---- info ----
    def info(self):
        m = self.manifest
        return {
            "dataset": m["dataset"], "origin": self.origin, "retrieval": self.retrieval,
            "embedding": ({"provider": self.provider, "model": self.model, "dim": self.dim,
                           "metric": self.emb_cfg.get("metric", "cosine")}
                          if self.has_vectors else None),
            "counts": {"entities": len(self.entities), "chunks": len(self.chunks),
                       "vectors": len(self.ids), "linked_entities": len(self._ent_chunks)},
            "ontology_types": m.get("ontology", {}).get("counts", {}).get("by_type", {}),
        }

    # ---- embedding ----
    def embed(self, text):
        if self.provider == "ollama":
            return _embed_ollama(text, self.model, self.ollama_url)
        if self.provider == "hashed":
            return _embed_hashed(text, self.dim)
        raise RuntimeError("unsupported embedding provider: %s" % self.provider)

    # ---- retrieval ----
    def _entity_labels(self, iris):
        return [self.entities[i]["label"] for i in iris if i in self.entities]

    def _facts(self, iris, packs):
        facts = []
        for iri in sorted(iris):
            e = self.entities.get(iri)
            if e and entity_in_scope(e, packs):
                facts.append({"label": e["label"], "tags": e.get("tags", []),
                              "summary": e.get("summary", "")})
        return facts

    def _hit(self, cid, score):
        c = self.chunks[cid]
        return {"id": cid, "doc": c["doc"], "score": round(float(score), 4),
                "heading_path": c.get("heading_path", []), **chunk_place(c),
                "entities": self._entity_labels(c.get("entities", [])), "text": c["text"]}

    def search(self, query, k=6, qvec=None, scope=None, close_over_requires=False):
        # qvec: optional precomputed query embedding (skips self.embed) — used by
        # the eval harness to batch-embed queries once.
        packs = self.scope(scope, close_over_requires)
        if self.retrieval == "ontology":
            return self.search_ontology(query, k=k, packs=packs)
        if self.retrieval == "hybrid":
            return self.search_hybrid(query, k=k, qvec=qvec, packs=packs)
        if self.retrieval == "entity":
            return self.search_entity(query, k=k, qvec=qvec, packs=packs)
        if self.retrieval == "fused":
            return self.search_fused(query, k=k, qvec=qvec, packs=packs)
        if not self.ids:
            return []
        q = qvec if qvec is not None else self.embed(query)
        top, scores = self._dense_top(q, k, packs)
        return [self._hit(self.ids[i], scores[i]) for i in top]

    # ---- embedding-free (ontology + lexical) retrieval ----
    def match_query_entities(self, query):
        return match_aliases(query, self._qmatch)

    def _lexical_score(self, cid, qterms, k1=1.2, b=0.75):
        tf = self._tf[cid]
        L = self._doc_len.get(cid, 1) or 1
        s = 0.0
        for t in qterms:
            f = tf.get(t, 0)
            if not f:
                continue
            df = self._df.get(t, 0)
            idf = math.log(1 + (self._N - df + 0.5) / (df + 0.5))
            s += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * L / self._avgdl))
        return s

    def _rank(self, query, k, packs=None):
        qe = self._scoped_entities(self.match_query_entities(query), packs)
        qterms = set(_tokenize(query))
        if qe:
            cand = set()
            for e in qe:
                cand.update(self._ent_chunks.get(e, []))
        else:
            # no entity in the query -> lexical scan over the whole corpus
            cand = set(self.chunks)
        cand = sorted(self._scoped_chunks(cand, packs))    # sorted: deterministic ties
        rows = []
        for cid in cand:
            ce = self.chunks[cid].get("entities", [])
            e_score = sum(self._idf_ent.get(e, 0.0) for e in ce if e in qe)
            l_score = self._lexical_score(cid, qterms)
            rows.append([cid, e_score, l_score])
        if not rows:
            return [], qe
        emax = max(r[1] for r in rows) or 1.0
        lmax = max(r[2] for r in rows) or 1.0
        for r in rows:
            we = 0.6 if qe else 0.0
            r.append(we * (r[1] / emax) + (1 - we) * (r[2] / lmax))
        rows.sort(key=lambda r: (-r[3], r[0]))
        return rows[:k], qe

    def search_ontology(self, query, k=6, packs=None):
        rows, _ = self._rank(query, k, packs)
        return [self._hit(cid, score) for cid, _e, _l, score in rows]

    # ---- hybrid: sparse candidates, dense (cosine) re-rank ----
    def _candidate_cids(self, query, packs=None):
        qe = self._scoped_entities(self.match_query_entities(query), packs)
        cand = set()
        for e in qe:
            cand.update(self._ent_chunks.get(e, []))
        return qe, set(self._scoped_chunks(cand, packs))

    def _hybrid_rank(self, query, k, qvec=None, packs=None):
        qe, cand = self._candidate_cids(query, packs)
        row = {cid: r for r, cid in enumerate(self.ids)}
        # fall back to full dense (within scope)
        cids = [c for c in cand if c in row] or self._scoped_chunks(self.ids, packs)
        if not cids:
            return [], qe
        qv = qvec if qvec is not None else self.embed(query)
        idx = np.fromiter((row[c] for c in cids), dtype=np.int64, count=len(cids))
        sims = self.mat[idx] @ qv
        order = np.argsort(-sims)[:k]
        return [(cids[i], float(sims[i])) for i in order], qe

    # ---- entity: question -> nearest entity descriptions -> their chunks ----
    def _entity_rank(self, query, k, qvec=None, packs=None, n_entities=None):
        if not self.has_entity_vectors:
            return [], []
        qv = qvec if qvec is not None else self.embed(query)
        rows = np.arange(len(self.ent_ids))
        if packs is not None:
            rows = np.fromiter((r for r in rows if entity_in_scope(self.entities[self.ent_ids[r]], packs)),
                               dtype=np.int64)
        if not len(rows):
            return [], []
        esims = self.ent_mat[rows] @ qv
        n = min(n_entities or max(2 * k, 10), len(rows))
        top = rows[np.argsort(-esims)[:n]]
        ents = [(self.ent_ids[r], float(self.ent_mat[r] @ qv)) for r in top]
        row = {cid: r for r, cid in enumerate(self.ids)} if self.has_vectors else {}
        ranked, seen = [], set()
        for iri, escore in ents:
            cids = [c for c in self._scoped_chunks(self._ent_chunks.get(iri, []), packs) if c not in seen]
            if row:   # within one entity, the passages closest to the question first
                cids.sort(key=lambda c: -(float(self.mat[row[c]] @ qv) if c in row else -1.0))
            for c in cids:
                seen.add(c)
                ranked.append((c, escore))
                if len(ranked) >= k:
                    return ranked, [i for i, _ in ents]
        return ranked, [i for i, _ in ents]

    def search_entity(self, query, k=6, qvec=None, packs=None):
        ranked, _ents = self._entity_rank(query, k, qvec=qvec, packs=packs)
        return [self._hit(cid, s) for cid, s in ranked]

    def answer_entity(self, query, k=6, expand=3, packs=None):
        ranked, ents = self._entity_rank(query, k + expand, packs=packs)
        used = [cid for cid, _s in ranked]
        facts = self._facts(set(ents[:k]) | {i for cid in used for i in self.chunks[cid].get("entities", [])},
                            packs)
        passages = [{"cite": cid, "doc": self.chunks[cid]["doc"],
                     "heading_path": self.chunks[cid].get("heading_path", []), **chunk_place(self.chunks[cid]),
                     "entities": self._entity_labels(self.chunks[cid].get("entities", [])),
                     "text": self.chunks[cid]["text"]} for cid in used]
        return {"query": query, "matched_entities": self._entity_labels(ents[:k]),
                "ontology_facts": facts, "passages": passages,
                "instruction": "Answer the query using ONLY these passages; cite by [cite]. "
                               "Use ontology_facts for grounding. Say so if insufficient."}

    # ---- fused: ontology + entity, reciprocal-rank fusion ----
    FUSION_DEPTH = 50
    FUSION_K = 60

    def _fused_rank(self, query, k, qvec=None, packs=None):
        """Reciprocal-rank fusion of the ontology ranking (names and keywords in the
        question) and the entity ranking (what the question describes). Either one
        alone misses questions the other answers; fused, the right passage is in the
        top 5-10 far more often (eval/README.md)."""
        rows, qe = self._rank(query, self.FUSION_DEPTH, packs)
        ents, ent_iris = self._entity_rank(query, self.FUSION_DEPTH, qvec=qvec, packs=packs)
        score = {}
        for r, (cid, *_rest) in enumerate(rows, 1):
            score[cid] = score.get(cid, 0.0) + 1.0 / (self.FUSION_K + r)
        for r, (cid, _s) in enumerate(ents, 1):
            score[cid] = score.get(cid, 0.0) + 1.0 / (self.FUSION_K + r)
        ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return ranked, qe, ent_iris

    def search_fused(self, query, k=6, qvec=None, packs=None):
        ranked, _qe, _ents = self._fused_rank(query, k, qvec=qvec, packs=packs)
        return [self._hit(cid, s) for cid, s in ranked]

    def answer_fused(self, query, k=6, expand=3, packs=None):
        ranked, qe, ents = self._fused_rank(query, k + expand, packs=packs)
        used = [cid for cid, _s in ranked]
        matched = sorted(set(qe)) + [e for e in ents[:k] if e not in qe]
        facts = self._facts(set(matched) | {i for cid in used[:k] for i in self.chunks[cid].get("entities", [])},
                            packs)
        passages = [{"cite": cid, "doc": self.chunks[cid]["doc"],
                     "heading_path": self.chunks[cid].get("heading_path", []), **chunk_place(self.chunks[cid]),
                     "entities": self._entity_labels(self.chunks[cid].get("entities", [])),
                     "text": self.chunks[cid]["text"]} for cid in used]
        return {"query": query, "matched_entities": self._entity_labels(matched),
                "ontology_facts": facts, "passages": passages,
                "instruction": "Answer the query using ONLY these passages; cite by [cite]. "
                               "Use ontology_facts for grounding. Say so if insufficient."}

    def search_hybrid(self, query, k=6, qvec=None, packs=None):
        ranked, _qe = self._hybrid_rank(query, k, qvec=qvec, packs=packs)
        return [self._hit(cid, s) for cid, s in ranked]

    def answer_hybrid(self, query, k=6, expand=3, packs=None):
        ranked, qe = self._hybrid_rank(query, k, packs=packs)
        chosen = [cid for cid, _s in ranked]
        seed = set(qe)
        for cid in chosen:
            seed.update(self.chunks[cid].get("entities", []))
        expanded = []
        if expand and seed:
            chosen_set, seen, cands = set(chosen), set(), []
            for iri in seed:
                for cid in self._ent_chunks.get(iri, []):
                    if cid in chosen_set or cid in seen or not chunk_in_scope(self.chunks[cid], packs):
                        continue
                    seen.add(cid)
                    cands.append((len(set(self.chunks[cid].get("entities", [])) & seed), cid))
            cands.sort(reverse=True)
            expanded = [cid for _, cid in cands[:expand]]
        used = chosen + expanded
        facts = self._facts({i for cid in used for i in self.chunks[cid].get("entities", [])} | set(qe),
                            packs)
        passages = [{"cite": cid, "doc": self.chunks[cid]["doc"],
                     "heading_path": self.chunks[cid].get("heading_path", []), **chunk_place(self.chunks[cid]),
                     "entities": self._entity_labels(self.chunks[cid].get("entities", [])),
                     "text": self.chunks[cid]["text"]} for cid in used]
        return {"query": query, "matched_entities": self._entity_labels(sorted(qe)),
                "ontology_facts": facts, "passages": passages,
                "instruction": "Answer the query using ONLY these passages; cite by [cite]. "
                               "Use ontology_facts for grounding. Say so if insufficient."}

    def answer(self, query, k=6, expand=3, scope=None, close_over_requires=False):
        packs = self.scope(scope, close_over_requires)
        if self.retrieval == "ontology":
            return self.answer_ontology(query, k=k, expand=expand, packs=packs)
        if self.retrieval == "hybrid":
            return self.answer_hybrid(query, k=k, expand=expand, packs=packs)
        if self.retrieval == "entity":
            return self.answer_entity(query, k=k, expand=expand, packs=packs)
        if self.retrieval == "fused":
            return self.answer_fused(query, k=k, expand=expand, packs=packs)
        q = self.embed(query)
        top, scores = self._dense_top(q, k, packs)
        chosen = [self.ids[i] for i in top]

        seed_ents = set()
        for cid in chosen:
            seed_ents.update(self.chunks[cid].get("entities", []))
        expanded = []
        if expand and seed_ents:
            chosen_set = set(chosen)
            id_to_row = {cid: r for r, cid in enumerate(self.ids)}
            seen, ranked = set(), []
            for iri in seed_ents:
                for cid in self._ent_chunks.get(iri, []):
                    if cid in chosen_set or cid in seen or not chunk_in_scope(self.chunks[cid], packs):
                        continue
                    seen.add(cid)
                    overlap = len(set(self.chunks[cid].get("entities", [])) & seed_ents)
                    ranked.append((overlap, float(scores[id_to_row[cid]]), cid))
            ranked.sort(reverse=True)
            expanded = [cid for _, _, cid in ranked[:expand]]

        used = chosen + expanded
        facts = self._facts({i for cid in used for i in self.chunks[cid].get("entities", [])}, packs)
        passages = [{"cite": cid, "doc": self.chunks[cid]["doc"],
                     "heading_path": self.chunks[cid].get("heading_path", []), **chunk_place(self.chunks[cid]),
                     "entities": self._entity_labels(self.chunks[cid].get("entities", [])),
                     "text": self.chunks[cid]["text"]} for cid in used]
        return {"query": query, "ontology_facts": facts, "passages": passages,
                "instruction": "Answer the query using ONLY these passages; cite by [cite]. "
                               "Use ontology_facts for grounding. Say so if insufficient."}

    def answer_ontology(self, query, k=6, expand=3, packs=None):
        rows, qe = self._rank(query, k, packs)
        chosen = [cid for cid, _e, _l, _s in rows]
        seed_ents = set(qe)
        for cid in chosen:
            seed_ents.update(self.chunks[cid].get("entities", []))
        expanded = []
        if expand and seed_ents:
            chosen_set, seen, ranked = set(chosen), set(), []
            for iri in seed_ents:
                for cid in self._ent_chunks.get(iri, []):
                    if cid in chosen_set or cid in seen or not chunk_in_scope(self.chunks[cid], packs):
                        continue
                    seen.add(cid)
                    overlap = len(set(self.chunks[cid].get("entities", [])) & seed_ents)
                    ranked.append((overlap, cid))
            ranked.sort(reverse=True)
            expanded = [cid for _, cid in ranked[:expand]]
        used = chosen + expanded
        facts = self._facts({i for cid in used for i in self.chunks[cid].get("entities", [])} | set(qe),
                            packs)
        passages = [{"cite": cid, "doc": self.chunks[cid]["doc"],
                     "heading_path": self.chunks[cid].get("heading_path", []), **chunk_place(self.chunks[cid]),
                     "entities": self._entity_labels(self.chunks[cid].get("entities", [])),
                     "text": self.chunks[cid]["text"]} for cid in used]
        return {"query": query, "matched_entities": self._entity_labels(sorted(qe)),
                "ontology_facts": facts, "passages": passages,
                "instruction": "Answer the query using ONLY these passages; cite by [cite]. "
                               "Use ontology_facts for grounding. Say so if insufficient."}

    # ---- ontology ----
    def _resolve_entity(self, key):
        if key in self.entities:
            return self.entities[key]
        iri = self._name_idx.get(_norm_name(key))
        return self.entities.get(iri) if iri else None

    def get_entity(self, key, scope=None, close_over_requires=False):
        packs = self.scope(scope, close_over_requires)
        e = self._resolve_entity(key)
        if not e or not entity_in_scope(e, packs):
            return None
        return entity_record(e, len(self._scoped_chunks(self._ent_chunks.get(e["iri"], []), packs)))

    def search_entities(self, query, limit=20, scope=None, close_over_requires=False):
        packs = self.scope(scope, close_over_requires)
        ql = query.lower()
        hits = []
        for e in self.entities.values():
            if not entity_in_scope(e, packs):
                continue
            hay = " ".join([e.get("label", "")] + e.get("aliases", []) + [e.get("summary", "")]).lower()
            if ql in hay:
                hits.append((len(self._scoped_chunks(self._ent_chunks.get(e["iri"], []), packs)), e))
        hits.sort(key=lambda x: -x[0])
        return [entity_row(e, n) for n, e in hits[:limit]]

    def entity_chunks(self, key, k=8, scope=None, close_over_requires=False):
        packs = self.scope(scope, close_over_requires)
        e = self._resolve_entity(key)
        if not e or not entity_in_scope(e, packs):
            return []
        cids = self._scoped_chunks(self._ent_chunks.get(e["iri"], []), packs)
        return [self._hit(cid, 1.0) for cid in cids[:k]]
