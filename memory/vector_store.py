"""
Vector Memory Store
Uses Qwen3-Embedding-0.6B for embeddings, Nemotron-3.5-Rerank for reranking,
and Nemotron-3.5-Parse for structured output parsing.

Supports dual environment:
- Termux: Mock embedder (no chromadb, no ONNX models)
- Shroot (Ubuntu): Real ChromaDB + ONNX models + llama.cpp
"""

import logging
import json
import uuid
import os
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass

import numpy as np

try:
    import chromadb
    from chromadb.config import Settings
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False

try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False

try:
    from llama_cpp import Llama
    LLAMA_CPP_AVAILABLE = True
except ImportError:
    LLAMA_CPP_AVAILABLE = False

logger = logging.getLogger(__name__)

# Detect environment
IN_SHROOT = os.environ.get("SHROOT_ENV") == "1" or Path("/.shroot").exists()
IN_TERMUX = "com.termux" in os.environ.get("PREFIX", "")


@dataclass
class MemoryEntry:
    id: str
    content: str
    embedding: List[float]
    metadata: Dict[str, Any]
    timestamp: float


class EmbeddingModel:
    """Qwen3-Embedding-0.6B ONNX model."""

    def __init__(self, model_path: str, device: str = "cpu"):
        if not ONNX_AVAILABLE:
            raise RuntimeError("onnxruntime not installed")

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def encode(self, texts: List[str]) -> np.ndarray:
        """Encode texts to embeddings using ONNX model."""
        # Proper tokenizer would go here - using simple approach for now
        import re
        max_len = 512
        input_ids = []

        for text in texts:
            words = re.findall(r'\b\w+\b', text.lower())
            # Simple vocabulary mapping (placeholder)
            tokens = [hash(w) % 30000 for w in words[:max_len]]
            tokens = tokens + [0] * (max_len - len(tokens))
            input_ids.append(tokens)

        input_array = np.array(input_ids, dtype=np.int64)
        outputs = self.session.run([self.output_name], {self.input_name: input_array})
        return outputs[0].astype(np.float32)


class RerankerModel:
    """Nemotron-3.5-Rerank ONNX model."""

    def __init__(self, model_path: str, device: str = "cpu"):
        if not ONNX_AVAILABLE:
            raise RuntimeError("onnxruntime not installed")

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_name = self.session.get_outputs()[0].name

    def rerank(self, query: str, documents: List[str], top_k: int = 10) -> List[Dict[str, Any]]:
        """Rerank documents by relevance to query using cross-encoder."""
        if not documents:
            return []

        # Prepare pairs for cross-encoder
        pairs = [[query, doc] for doc in documents]

        # Simple tokenization for pairs
        import re
        max_len = 512
        input_ids = []
        attention_masks = []

        for q, d in pairs:
            q_tokens = [hash(w) % 30000 for w in re.findall(r'\b\w+\b', q.lower())[:max_len//2]]
            d_tokens = [hash(w) % 30000 for w in re.findall(r'\b\w+\b', d.lower())[:max_len//2]]
            combined = q_tokens + [102] + d_tokens  # 102 = [SEP]
            combined = combined + [0] * (max_len - len(combined))
            input_ids.append(combined)
            attention_masks.append([1] * min(len(combined), max_len) + [0] * max(0, max_len - len(combined)))

        input_array = np.array(input_ids, dtype=np.int64)
        mask_array = np.array(attention_masks, dtype=np.int64)

        outputs = self.session.run([self.output_name], {
            self.input_names[0]: input_array,
            self.input_names[1]: mask_array if len(self.input_names) > 1 else mask_array,
        })
        scores = outputs[0].flatten()

        results = [{"index": i, "score": float(s), "text": doc} for i, (doc, s) in enumerate(zip(documents, scores))]
        return sorted(results, key=lambda x: x["score"], reverse=True)[:top_k]


class ParserModel:
    """Nemotron-3.5-Parse GGUF model for structured output."""

    def __init__(self, model_path: str, device: str = "cpu"):
        if not LLAMA_CPP_AVAILABLE:
            raise RuntimeError("llama-cpp-python not installed")

        n_gpu_layers = -1 if device in ("cuda", "metal") else 0
        self.llm = Llama(model_path=model_path, n_gpu_layers=n_gpu_layers, verbose=False, n_ctx=4096)

    def parse(self, text: str, schema: Dict[str, Any]) -> Dict[str, Any]:
        """Parse text into structured format."""
        prompt = f"""Parse the following text into JSON according to the schema.

Schema: {json.dumps(schema, indent=2)}

Text: {text}

Output valid JSON only:"""

        response = self.llm(prompt, max_tokens=1024, temperature=0.1, stop=["```"])
        result_text = response["choices"][0]["text"]

        try:
            return json.loads(result_text)
        except json.JSONDecodeError:
            logger.warning("Failed to parse structured output")
            return {"raw": result_text}


class VectorMemory:
    """Vector memory store with ChromaDB backend (Shroot only)."""

    def __init__(self, db_path: str, embedder: EmbeddingModel,
                 reranker: Optional[RerankerModel] = None,
                 parser: Optional[ParserModel] = None):
        if not CHROMA_AVAILABLE:
            raise RuntimeError("chromadb not installed. Install with: pip install chromadb")

        self.embedder = embedder
        self.reranker = reranker
        self.parser = parser

        # Initialize ChromaDB
        self.client = chromadb.PersistentClient(
            path=db_path,
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_or_create_collection(
            name="vis_obj_dctn_svg_memory",
            metadata={"hnsw:space": "cosine"}
        )

        logger.info(f"Vector memory initialized at {db_path}")

    def add(self, content: str, metadata: Optional[Dict] = None) -> str:
        """Add a memory entry."""
        entry_id = str(uuid.uuid4())
        embedding = self.embedder.encode([content])[0].tolist()

        meta = dict(metadata) if metadata else {}
        meta["timestamp"] = __import__("time").time()

        self.collection.add(
            ids=[entry_id],
            embeddings=[embedding],
            documents=[content],
            metadatas=[meta]
        )

        return entry_id

    def query(self, query_text: str, top_k: int = 5,
              filter_metadata: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """Query memory with optional reranking."""
        query_embedding = self.embedder.encode([query_text])[0].tolist()

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k * 2,
            where=filter_metadata,
        )

        documents = results["documents"][0] if results["documents"] else []
        metadatas = results["metadatas"][0] if results["metadatas"] else []
        distances = results["distances"][0] if results["distances"] else []

        entries = []
        for i, (doc, meta, dist) in enumerate(zip(documents, metadatas, distances)):
            entries.append({
                "content": doc,
                "metadata": meta,
                "distance": dist,
                "similarity": 1.0 - dist,
            })

        if self.reranker and entries:
            reranked = self.reranker.rerank(query_text, [e["content"] for e in entries], top_k)
            entries = [entries[r["index"]] for r in reranked]
            for e, r in zip(entries, reranked):
                e["rerank_score"] = r["score"]

        return entries[:top_k]

    def parse_structured(self, text: str, schema: Dict[str, Any]) -> Dict[str, Any]:
        """Parse text into structured format using Nemotron-Parse."""
        if self.parser:
            return self.parser.parse(text, schema)
        return {"error": "Parser not available"}


class MockVectorMemory:
    """In-memory mock for Termux environment."""

    def __init__(self):
        self.entries: List[Dict] = []
        self.counter = 0

    def add(self, content: str, metadata: Optional[Dict] = None) -> str:
        self.counter += 1
        entry_id = f"mock_{self.counter}"
        meta = dict(metadata) if metadata else {}
        meta["timestamp"] = __import__("time").time()
        self.entries.append({
            "id": entry_id,
            "content": content,
            "metadata": meta,
        })
        return entry_id

    def query(self, query_text: str, top_k: int = 5,
              filter_metadata: Optional[Dict] = None) -> List[Dict[str, Any]]:
        # Simple text matching fallback
        results = []
        for entry in self.entries[-top_k:]:
            results.append({
                "content": entry["content"],
                "metadata": entry["metadata"],
                "distance": 0.5,
                "similarity": 0.5,
            })
        return results

    def parse_structured(self, text: str, schema: Dict[str, Any]) -> Dict[str, Any]:
        return {"error": "Parser not available in Termux mock"}


class MockEmbedder:
    """Mock embedder for Termux."""

    def encode(self, texts: List[str]) -> np.ndarray:
        embeddings = []
        for text in texts:
            np.random.seed(hash(text) % 2**32)
            emb = np.random.randn(1024).astype(np.float32)
            embeddings.append(emb)
        return np.array(embeddings)


# Global instances
_memory = None
_embedder = None
_reranker = None
_parser = None


def _get_memory(config: Optional[Dict] = None):
    """Get or create global memory instance (real or mock based on environment)."""
    global _memory, _embedder, _reranker, _parser

    if _memory is not None:
        return _memory

    db_path = config.get("memory", {}).get("vector_db_path", "data/vector_db") if config else "data/vector_db"
    Path(db_path).mkdir(parents=True, exist_ok=True)

    if IN_SHROOT and CHROMA_AVAILABLE:
        # Real ChromaDB in Shroot
        logger.info("Initializing real ChromaDB memory (Shroot)")

        try:
            embedder_path = config.get("models", {}).get("embedder", {}).get("path", "models/qwen3-embedding-0.6b.onnx") if config else "models/qwen3-embedding-0.6b.onnx"
            if Path(embedder_path).exists():
                _embedder = EmbeddingModel(embedder_path, device="cpu")
            else:
                logger.warning(f"Embedder not found: {embedder_path}")
                _embedder = MockEmbedder()
        except Exception as e:
            logger.warning(f"Failed to load embedder: {e}")
            _embedder = MockEmbedder()

        try:
            reranker_path = config.get("models", {}).get("reranker", {}).get("path", "models/nemotron-3.5-rerank-1b.onnx") if config else "models/nemotron-3.5-rerank-1b.onnx"
            if Path(reranker_path).exists():
                _reranker = RerankerModel(reranker_path, device="cpu")
        except Exception as e:
            logger.warning(f"Failed to load reranker: {e}")

        try:
            parser_path = config.get("models", {}).get("parser", {}).get("path", "models/nemotron-parse-f16.gguf") if config else "models/nemotron-parse-f16.gguf"
            if Path(parser_path).exists():
                _parser = ParserModel(parser_path, device="cpu")
        except Exception as e:
            logger.warning(f"Failed to load parser: {e}")

        _memory = VectorMemory(db_path, _embedder, _reranker, _parser)
    else:
        # Mock in Termux
        logger.info("Initializing mock memory (Termux)")
        _embedder = MockEmbedder()
        _memory = MockVectorMemory()

    return _memory


async def query_memory(query: str, top_k: int = 5, config: Optional[Dict] = None) -> Dict[str, Any]:
    """Query vector memory for relevant context."""
    try:
        memory = _get_memory(config)
        results = memory.query(query, top_k=top_k)

        return {
            "success": True,
            "query": query,
            "results": results,
            "count": len(results),
        }
    except Exception as e:
        logger.exception("Memory query failed")
        return {"success": False, "error": str(e), "results": []}


async def store_memory(content: str, metadata: Optional[Dict] = None, config: Optional[Dict] = None) -> Dict[str, Any]:
    """Store information in vector memory."""
    try:
        memory = _get_memory(config)
        entry_id = memory.add(content, metadata)

        return {
            "success": True,
            "entry_id": entry_id,
            "content": content,
        }
    except Exception as e:
        logger.exception("Memory store failed")
        return {"success": False, "error": str(e)}