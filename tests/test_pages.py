"""Every row a chunk makes (search, entity_chunks, answer passages) carries the chunk's place in
its book when the dataset keeps one: `seq`, `page`, `page_end`, `page_label` (OnToRag 0.1
chunk.schema.json). A client cites "p. 3" (the printed number) and keeps the book's order from
them. Chunks without them give exactly the rows they gave before. Invented text only.

    uv run --python 3.12 --with pytest --with pytest-asyncio --with fakeredis --with numpy \
        --with redis --with "mcp>=1.6,<2" pytest tests/test_pages.py
"""
import json

import pytest

from ontorag_mcp.store import Dataset, LocalSource, chunk_place

NS = "https://example.org/briefs/"
BEFORE = {"id", "doc", "score", "heading_path", "entities", "text"}
CHUNKS = [
    # a printed book: physical page 5 prints "3"; one chunk runs over to the next page
    {"id": "b::0000", "doc": "b", "seq": 0, "page": 5, "page_label": "3", "heading_path": ["Briefs", "The Lantern"],
     "text": "The lantern mission begins at the canal.", "entities": [NS + "Lantern"]},
    {"id": "b::0001", "doc": "b", "seq": 1, "page": 5, "page_end": 6, "page_label": "3",
     "heading_path": ["Briefs", "The Lantern", "Aftermath"], "text": "The lantern mission ends at dawn.",
     "entities": [NS + "Lantern"]},
    # a chunk of a source without pages (Markdown): no place fields at all
    {"id": "b::0002", "doc": "b", "heading_path": ["Notes"], "text": "A lantern note without a page.",
     "entities": [NS + "Lantern"]},
]


@pytest.fixture
def dataset_dir(tmp_path):
    for d in ("ontology", "content/chunks"):
        (tmp_path / d).mkdir(parents=True)
    (tmp_path / "manifest.json").write_text(json.dumps({
        "ontorag": "0.1", "dataset": {"id": "t", "name": "test", "version": "1"},
        "ontology": {"graph": "ontology/world.ttl", "entity_index": "ontology/entities.jsonl"},
        "content": {"chunks_glob": "content/chunks/*.jsonl"},
        "composition": {"model": "packs", "registry": "content/books.json"}}))
    (tmp_path / "content" / "books.json").write_text(json.dumps({"b": {"requires": []}}))
    (tmp_path / "ontology" / "entities.jsonl").write_text(json.dumps(
        {"iri": NS + "Lantern", "types": [NS + "Mission"], "label": "The Lantern", "aliases": ["lantern"],
         "summary": "", "tags": [], "attestedIn": ["b"], "definedIn": ["b"]}) + "\n")
    (tmp_path / "content" / "chunks" / "b.jsonl").write_text("".join(json.dumps(c) + "\n" for c in CHUNKS))
    return tmp_path


def check(rows, idkey="id"):
    by = {r[idkey]: r for r in rows}
    assert by["b::0000"]["page"] == 5 and by["b::0000"]["page_label"] == "3" and by["b::0000"]["seq"] == 0
    assert "page_end" not in by["b::0000"]
    assert by["b::0001"]["page_end"] == 6 and by["b::0001"]["seq"] == 1
    if "b::0002" in by:  # no place in the dataset: the row is as it always was
        assert not {"seq", "page", "page_end", "page_label"} & set(by["b::0002"])


def test_helper():
    assert chunk_place(CHUNKS[1]) == {"seq": 1, "page": 5, "page_end": 6, "page_label": "3"}
    assert chunk_place(CHUNKS[2]) == {} and chunk_place({"page": None}) == {}


@pytest.mark.asyncio
async def test_rows_keep_the_page(dataset_dir):
    ds = await Dataset.from_source(LocalSource(str(dataset_dir)), retrieval="ontology")
    hits = ds.search("lantern", k=10)
    assert {h["id"] for h in hits} == {"b::0000", "b::0001", "b::0002"}
    check(hits)
    for h in hits:  # nothing taken away
        assert BEFORE <= set(h)
    check(ds.entity_chunks("The Lantern", k=10))
    check(ds.answer("lantern", k=3, expand=0)["passages"], idkey="cite")


@pytest.mark.asyncio
async def test_redis_rows_keep_the_page(dataset_dir):
    fakeredis = pytest.importorskip("fakeredis")
    from ontorag_mcp.redis_store import RedisDataset
    ds = RedisDataset(fakeredis.aioredis.FakeRedis(decode_responses=True), "t",
                      LocalSource(str(dataset_dir)), mode="ontology")
    check(await ds.search("lantern", k=10))
    check(await ds.entity_chunks("The Lantern", k=10))
    check((await ds.answer("lantern", k=3, expand=0))["passages"], idkey="cite")
