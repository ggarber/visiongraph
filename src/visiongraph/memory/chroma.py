"""ChromaMemory: a Memory in Chroma (https://www.trychroma.com), running in this process.

pip install "visiongraph[memory]". In memory when `path` is None, persistent in that folder
otherwise. Texts are embedded with Chroma's default model (all-MiniLM-L6-v2, ONNX on the CPU,
downloaded once into ~/.cache/chroma): no server and no API key.
"""

import threading
import uuid

from .base import Memory, MemoryItem


def _clean(metadata):
    """Chroma only stores str, int, float and bool values, and no empty dicts."""
    out = {}
    for k, v in (metadata or {}).items():
        if v is None:
            continue
        out[str(k)] = v if isinstance(v, (str, int, float, bool)) else str(v)
    return out or None


class ChromaMemory(Memory):
    """`path`: a folder to keep the memory in (None: in memory only, gone with the process).
    `collection`: the collection's name (3-512 characters: letters, digits, `.`, `_`, `-`), so one
    folder can hold the memories of several agents. `embedding_function`: any Chroma embedding
    function (default: Chroma's own model). Thread-safe."""

    def __init__(self, path=None, collection="visiongraph", embedding_function=None):
        try:
            import chromadb
        except ImportError as e:
            raise ImportError('ChromaMemory needs chromadb: pip install "visiongraph[memory]"') from e
        self.path = path
        self.client = chromadb.PersistentClient(path=path) if path else chromadb.EphemeralClient()
        options = {"metadata": {"hnsw:space": "cosine"}}   # score = 1 - cosine distance
        if embedding_function is not None:
            options["embedding_function"] = embedding_function
        self.name = collection
        self._options = options
        self.collection = self.client.get_or_create_collection(collection, **options)
        self._lock = threading.Lock()

    def __len__(self):
        with self._lock:
            return self.collection.count()

    def add(self, text, metadata=None):
        item_id = uuid.uuid4().hex
        with self._lock:
            self.collection.add(ids=[item_id], documents=[text], metadatas=[_clean(metadata)])
        return item_id

    def search(self, query, k=5):
        with self._lock:
            n = min(k, self.collection.count())
            if n <= 0 or not query:
                return []
            r = self.collection.query(query_texts=[query], n_results=n)
        return [MemoryItem(text, metadata or {}, round(1.0 - distance, 4), item_id)
                for item_id, text, metadata, distance in zip(r["ids"][0], r["documents"][0], r["metadatas"][0],
                                                             r["distances"][0])]

    def clear(self):
        with self._lock:
            self.client.delete_collection(self.name)
            self.collection = self.client.get_or_create_collection(self.name, **self._options)
