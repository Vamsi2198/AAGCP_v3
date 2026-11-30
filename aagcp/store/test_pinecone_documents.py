from types import SimpleNamespace

import numpy as np
import pytest

from aagcp.detect.detector import PIIDetector
from aagcp.migrate.migrator import Migrator
from aagcp.scan.scanner import Scanner
from aagcp.store.connectors import PineconeConnector, VectorRecord
from aagcp.vault import PseudonymVault


class FakeDocuments:
    def __init__(self, documents):
        self.records = documents
        self.search_calls = []
        self.upsert_batch_sizes = []

    def list(self, *, namespace, limit=None):
        ids = list(self.records)
        if limit is not None:
            ids = ids[:limit]
        return [{"id": doc_id} for doc_id in ids]

    def fetch(self, *, namespace, ids):
        return SimpleNamespace(documents={
            doc_id: dict(self.records[doc_id])
            for doc_id in ids if doc_id in self.records
        })

    def upsert(self, *, namespace, documents):
        self.upsert_batch_sizes.append(len(documents))
        for document in documents:
            self.records[document["_id"]] = {
                key: value for key, value in document.items() if key != "_id"
            }

    def search(self, *, namespace, top_k, score_by, filter, include_fields):
        self.search_calls.append({
            "namespace": namespace,
            "top_k": top_k,
            "score_by": score_by,
            "filter": filter,
            "include_fields": include_fields,
        })
        doc_id, fields = next(iter(self.records.items()))
        return SimpleNamespace(matches=[
            {"_id": doc_id, "_score": 0.9, **fields}
        ][:top_k])

    def delete(self, *, namespace, ids):
        for doc_id in ids:
            self.records.pop(doc_id, None)


class FakeIndex:
    def __init__(self, documents):
        self.documents = FakeDocuments(documents)

    def describe_index_stats(self):
        return {"total_vector_count": len(self.documents.records)}


DOCUMENT_SCHEMA = {
    "fields": {
        "body": {"type": "string"},
        "embedding": {"type": "dense_vector", "dimension": 3},
    }
}

INTEGRATED_EMBEDDING_SCHEMA = {
    "fields": {
        "title": {"type": "string", "full_text_search": {}},
        "chunk_text": {
            "type": "string",
            "full_text_search": {},
            "embed": {"model": "llama-text-embed-v2"},
        },
    }
}


def test_document_index_scan_fetch_and_clean_upsert_use_documents_api():
    index = FakeIndex({
        "doc-1": {
            "body": "contact name@example.com",
            "embedding": [0.1, 0.2, 0.3],
            "category": "support",
        },
    })
    connector = PineconeConnector(index, schema=DOCUMENT_SCHEMA)

    batches = list(connector.iter_all(batch=1))
    assert len(batches) == 1
    record = batches[0][0]
    assert record.id == "doc-1"
    assert record.source_text == "contact name@example.com"
    np.testing.assert_allclose(record.vector, [0.1, 0.2, 0.3])

    record.source_text = "contact [EMAIL]"
    record.vector = np.array([0.3, 0.2, 0.1])
    connector.upsert([record])

    assert index.documents.records["doc-1"] == {
        "body": "contact [EMAIL]",
        "embedding": [0.3, 0.2, 0.1],
        "category": "support",
    }


def test_document_index_query_and_delete_use_documents_api():
    index = FakeIndex({
        "doc-1": {
            "body": "safe text",
            "embedding": [0.1, 0.2, 0.3],
        },
    })
    connector = PineconeConnector(index, schema=DOCUMENT_SCHEMA)

    result = connector.query(np.array([0.1, 0.2, 0.3]), k=1)
    assert result == [{
        "id": "doc-1",
        "score": 0.9,
        "source_text": "safe text",
        "metadata": {"body": "safe text"},
    }]

    connector.delete(["doc-1"])
    assert index.documents.records == {}


def test_document_index_requires_field_configuration_when_schema_is_ambiguous():
    schema = {
        "fields": {
            "body": {"type": "string"},
            "title": {"type": "string"},
            "embedding": {"type": "dense_vector"},
        }
    }

    with pytest.raises(ValueError, match="PINECONE_TEXT_FIELD"):
        PineconeConnector(FakeIndex({}), schema=schema)


def test_integrated_embedding_schema_scans_and_cleans_each_text_field(tmp_path):
    index = FakeIndex({
        "doc-1": {
            "title": "Contact alice@example.com",
            "chunk_text": "Email bob@example.com for help",
            "category": "support",
        },
    })
    connector = PineconeConnector(index, schema=INTEGRATED_EMBEDDING_SCHEMA)
    detector = PIIDetector()
    report = Scanner(detector).scan(connector)

    assert connector.uses_integrated_embeddings
    assert connector.source_text_field == "chunk_text"
    assert report.total_pii_instances == 2
    assert report.cleanable == 1

    class EmbedderMustNotRun:
        def embed(self, text):
            raise AssertionError("Pinecone should embed the updated text itself")

    migration = Migrator(
        detector,
        PseudonymVault(path=str(tmp_path / "vault.json"), secret=b"x" * 32),
        EmbedderMustNotRun(),
    ).clean(connector, report)

    saved = index.documents.records["doc-1"]
    assert "alice@example.com" not in saved["title"]
    assert "bob@example.com" not in saved["chunk_text"]
    assert "category" in saved
    assert migration.reembedded == 1


def test_integrated_embedding_queries_use_text_query():
    index = FakeIndex({
        "doc-1": {
            "title": "Title",
            "chunk_text": "Chunk body",
        },
    })
    connector = PineconeConnector(index, schema=INTEGRATED_EMBEDDING_SCHEMA)

    connector.query_integrated("a safe query", k=2)

    assert index.documents.search_calls[0]["score_by"] == [{
        "type": "embed",
        "fields": ["chunk_text"],
        "query": "a safe query",
    }]


def test_integrated_embedding_upsert_ignores_external_vector_values():
    index = FakeIndex({})
    connector = PineconeConnector(index, schema=INTEGRATED_EMBEDDING_SCHEMA)

    connector.upsert([
        VectorRecord("new-doc", np.array([0.1, 0.2]), "new text", {})
    ])

    assert index.documents.records["new-doc"] == {"chunk_text": "new text"}


def test_integrated_embedding_upsert_splits_requests_at_pinecone_limit():
    index = FakeIndex({})
    connector = PineconeConnector(index, schema=INTEGRATED_EMBEDDING_SCHEMA)
    records = [
        VectorRecord(f"doc-{i}", np.array([0.1]), f"text {i}", {})
        for i in range(100)
    ]

    connector.upsert(records)

    assert index.documents.upsert_batch_sizes == [96, 4]
    assert len(index.documents.records) == 100
