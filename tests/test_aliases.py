"""search_entities and get_entity pass the entity's other names (`aliases`) and the IRIs the
dataset says are the same thing (`sameAs`), so a client can join entities across datasets.
The original six fields stay as they were; ONTORAG_ENTITY_ALIASES=off leaves the new ones out.

    uv run --python 3.12 --with pytest --with pytest-asyncio --with fakeredis --with numpy \
        --with redis --with "mcp>=1.6,<2" pytest tests/test_aliases.py
"""
import json

import pytest

from ontorag_mcp import store
from ontorag_mcp.store import Dataset, LocalSource, entity_aliases, entity_same_as

NS = "https://example.org/ds/"
OTHER = "https://example.org/other/id/"

ENTITIES = [
    {"iri": NS + "Momentum", "types": [NS + "Rule"], "label": "Momentum",
     "aliases": ["Momentum", "momentum", "Momentum pool", ""],
     "summary": "the players' pool", "tags": [], "attestedIn": ["core"], "definedIn": ["core"],
     "sameAs": [OTHER + "momentum", {"@id": OTHER + "momentum-2"}, NS + "Momentum", "not-an-iri"]},
    {"iri": NS + "Threat", "types": [NS + "Rule"], "label": "Threat", "aliases": ["Threat"],
     "summary": "the GM's pool", "tags": [], "attestedIn": ["core"], "definedIn": ["core"],
     "owl:sameAs": OTHER + "threat"},
    {"iri": NS + "Plain", "types": [NS + "Thing"], "label": "Plain", "summary": "no aliases key",
     "tags": [], "attestedIn": ["core"], "definedIn": ["core"]},
]

ORIGINAL = {"iri", "label", "types", "tags", "summary", "linked_chunks"}


@pytest.fixture
def dataset_dir(tmp_path):
    for d in ("ontology", "content/chunks"):
        (tmp_path / d).mkdir(parents=True)
    (tmp_path / "manifest.json").write_text(json.dumps({
        "ontorag": "0.1", "dataset": {"id": "t", "name": "test", "version": "1"},
        "ontology": {"graph": "ontology/world.ttl", "entity_index": "ontology/entities.jsonl"},
        "content": {"chunks_glob": "content/chunks/*.jsonl"},
        "composition": {"model": "packs", "registry": "content/books.json"}}))
    (tmp_path / "content" / "books.json").write_text(json.dumps({"core": {"requires": []}}))
    (tmp_path / "ontology" / "entities.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ENTITIES))
    (tmp_path / "content" / "chunks" / "core.jsonl").write_text("".join(
        json.dumps({"id": "c%d" % i, "doc": "core", "text": "Momentum and Threat, part %d" % i,
                    "entities": [NS + "Momentum", NS + "Threat"]}) + "\n" for i in range(3)))
    return tmp_path


def test_helpers():
    m, t, p = ENTITIES
    assert entity_aliases(m) == ["Momentum pool"]          # no label, no repeats, no blanks
    assert entity_same_as(m) == [OTHER + "momentum", OTHER + "momentum-2"]   # not itself, IRIs only
    assert entity_same_as(t) == [OTHER + "threat"]         # owl:sameAs, a single value
    assert entity_aliases(p) == [] and entity_same_as(p) == []


@pytest.mark.asyncio
async def test_search_entities_rows(dataset_dir):
    ds = await Dataset.from_source(LocalSource(str(dataset_dir)), retrieval="ontology")
    rows = {r["label"]: r for r in ds.search_entities("", limit=10)}
    assert set(rows) == {"Momentum", "Threat", "Plain"}
    for r in rows.values():
        assert ORIGINAL <= set(r) and set(r) - ORIGINAL == {"aliases", "sameAs"}
    assert rows["Momentum"]["aliases"] == ["Momentum pool"]
    assert rows["Momentum"]["sameAs"] == [OTHER + "momentum", OTHER + "momentum-2"]
    assert rows["Threat"]["sameAs"] == [OTHER + "threat"] and rows["Plain"]["aliases"] == []
    assert rows["Momentum"]["linked_chunks"] == 3
    # an alias still finds the entity
    assert [r["label"] for r in ds.search_entities("momentum pool")] == ["Momentum"]
    rec = ds.get_entity("Momentum pool")
    assert rec["label"] == "Momentum" and rec["sameAs"] == [OTHER + "momentum", OTHER + "momentum-2"]
    assert "Momentum pool" in rec["aliases"]               # the record keeps the dataset's list


@pytest.mark.asyncio
async def test_switch_off_keeps_the_old_rows(dataset_dir, monkeypatch):
    monkeypatch.setattr(store, "ENTITY_ALIASES", False)
    ds = await Dataset.from_source(LocalSource(str(dataset_dir)), retrieval="ontology")
    for r in ds.search_entities("", limit=10):
        assert set(r) == ORIGINAL
    assert "sameAs" in ds.get_entity("Momentum")             # the dataset's own key, untouched
    assert "sameAs" not in ds.get_entity("Plain")


@pytest.mark.asyncio
async def test_redis_rows(dataset_dir):
    fakeredis = pytest.importorskip("fakeredis")
    from ontorag_mcp.redis_store import RedisDataset
    ds = RedisDataset(fakeredis.aioredis.FakeRedis(decode_responses=True), "t",
                      LocalSource(str(dataset_dir)), mode="ontology")
    rows = {r["label"]: r for r in await ds.search_entities("Momentum Threat")}
    assert rows["Momentum"]["aliases"] == ["Momentum pool"]
    assert rows["Threat"]["sameAs"] == [OTHER + "threat"]
    assert (await ds.get_entity("Threat"))["sameAs"] == [OTHER + "threat"]
