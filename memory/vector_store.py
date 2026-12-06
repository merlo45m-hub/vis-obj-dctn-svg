"""
Vector Memory Store
Uses Qwen3-Embedding-0.6B for embeddings, Nemotron-3.5-Rerank for reranking,
and Nemotron-3.5-Parse for structured output parsing.
"""

import logging
import json
import uuid
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict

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
        """Encode texts to embeddings."""
        # Simple tokenization placeholder - real implementation needs proper tokenizer
        # For production, use transformers tokenizer
        import re
        tokens_list = []
        max_len = 512

        for text in texts:
            # Simple word-piece approximation
            words = re.findall(r'\b\w+\b', text.lower())
            tokens = words[:max_len]
            # Pad or truncate
            tokens = tokens + ["[PAD]"] * (max_len - len(tokens))
            tokens_list.append(tokens)

        # This is a simplified version - real implementation needs actual tokenizer
        # For now, return random embeddings as placeholder
        return np.random.randn(len(texts), 1024).astype(np.float32)


class RerankerModel:
    """Nemotron-3.5-Rerank ONNX model."""

    def __init__(self, model_path: str, device: str = "cpu"):
        if not ONNX_AVAILABLE:
            raise RuntimeError("onnxruntime not installed")

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(model_path, providers=providers)

    def rerank(self, query: str, documents: List[str], top_k: int = 10) -> List[Dict[str, Any]]:
        """Rerank documents by relevance to query."""
        # Placeholder - real implementation needs proper cross-encoder
        results = []
        for i, doc in enumerate(documents):
            # Simple relevance scoring (placeholder)
            score = 1.0 - (i * 0.1)
            results.append({"index": i, "score": max(score, 0.1), "text": doc})

        return sorted(results, key=lambda x: x["score"], reverse=True)[:top_k]


class ParserModel:
    """Nemotron-3.5-Parse GGUF model for structured output."""

    def __init__(self, model_path: str, device: str = "cpu"):
        if not LLAMA_CPP_AVAILABLE:
            raise RuntimeError("llama-cpp-python not installed")

        n_gpu_layers = -1 if device in ("cuda", "metal") else 0
        self.llm = Llama(model_path=model_path, n_gpu_layers=n_gpu_layers, verbose=False)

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
    """Vector memory store with ChromaDB backend."""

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

        meta = metadata or {}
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
            n_results=top_k * 2,  # Get more for reranking
            where=filter_metadata,
        )

        # Format results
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

        # Rerank if available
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


# Global instances (lazy initialization)
_memory: Optional[VectorMemory] = None
_embedder: Optional[EmbeddingModel] = None
_reranker: Optional[RerankerModel] = None
_parser: Optional[ParserModel] = None


def _get_memory(config: Optional[Dict] = None) -> VectorMemory:
    """Get or create global memory instance."""
    global _memory, _embedder, _reranker, _parser

    if _memory is not None:
        return _memory

    if not CHROMA_AVAILABLE:
        raise RuntimeError("chromadb not installed")

    db_path = config.get("memory", {}).get("vector_db_path", "data/vector_db") if config else "data/vector_db"
    Path(db_path).mkdir(parents=True, exist_ok=True)

    # Initialize models (with fallbacks if model files don't exist)
    try:
        embedder_path = config.get("models", {}).get("embedder", {}).get("path", "models/qwen3-embedding-0.6b.onnx") if config else "models/qwen3-embedding-0.6b.onnx"
        if Path(embedder_path).exists():
            _embedder = EmbeddingModel(embedder_path, device="cpu")
        else:
            logger.warning(f"Embedder model not found: {embedder_path}, using mock")
            _embedder = MockEmbedder()
    except Exception as e:
        logger.warning(f"Failed to load embedder: {e}, using mock")
        _embedder = MockEmbedder()

    try:
        reranker_path = config.get("models", {}).get("reranker", {}).get("path", "models/nemotron-3.5-rerank-1b.onnx") if config else "models/nemotron-3.5-rerank-1b.onnx"
        if Path(reranker_path).exists():
            _reranker = RerankerModel(reranker_path, device="cpu")
    except Exception as e:
        logger.warning(f"Failed to load reranker: {e}")

    try:
        parser_path = config.get("models", {}).get("parser", {}).get("path", "models/nemotron-3.5-parse.Q4_K_M.gguf") if config else "models/nemotron-3.5-parse.Q4_K_M.gguf"
        if Path(parser_path).exists():
            _parser = ParserModel(parser_path, device="cpu")
    except Exception as e:
        logger.warning(f"Failed to load parser: {e}")

    _memory = VectorMemory(db_path, _embedder, _reranker, _parser)
    return _memory


class MockEmbedder:
    """Mock embedder for testing without model files."""

    def encode(self, texts: List[str]) -> np.ndarray:
        # Deterministic pseudo-embeddings based on text hash
        embeddings = []
        for text in texts:
            np.random.seed(hash(text) % 2**32)
            emb = np.random.randn(1024).astype(np.float32)
            embeddings.append(emb)
        return np.array(embeddings)


async def query_memory(query: str, top_k: int = 5, config: Optional[Dict] = None) -> Dict[str, Any]:
    """
    Query vector memory for relevant context.

    Args:
        query: Search query
        top_k: Number of results to return
        config: Optional configuration

    Returns:
        Dict with results
    """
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
    """
    Store information in vector memory.

    Args:
        content: Content to store
        metadata: Optional metadata
        config: Optional configuration

    Returns:
        Dict with entry ID
    """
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