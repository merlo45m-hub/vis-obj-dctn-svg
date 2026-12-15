"""Unit tests for default model fallback paths and config resolution."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as project_config  # noqa: E402
from memory import vector_store  # noqa: E402
from svg_gen import generator  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_module_globals(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generator, "_ensemble", None)
    monkeypatch.setattr(vector_store, "_memory", None)
    monkeypatch.setattr(vector_store, "_embedder", None)
    monkeypatch.setattr(vector_store, "_reranker", None)
    monkeypatch.setattr(vector_store, "_parser", None)


def _patch_model_exists(monkeypatch: pytest.MonkeyPatch, existing_models: set[str]) -> list[str]:
    orig_exists = Path.exists
    checked_paths: list[str] = []

    def fake_exists(self: Path) -> bool:
        path_str = str(self)
        if path_str.startswith("models/"):
            checked_paths.append(path_str)
            return path_str in existing_models
        return orig_exists(self)

    monkeypatch.setattr(Path, "exists", fake_exists)
    return checked_paths


def _patch_vector_db_mkdir(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    orig_mkdir = Path.mkdir
    created_dirs: list[str] = []

    def fake_mkdir(self: Path, mode: int = 0o777, parents: bool = False, exist_ok: bool = False) -> None:
        if str(self) == "data/vector_db":
            created_dirs.append(str(self))
            return None
        return orig_mkdir(self, mode=mode, parents=parents, exist_ok=exist_ok)

    monkeypatch.setattr(Path, "mkdir", fake_mkdir)
    return created_dirs


def _make_fake_svg_generator(
    created: list[dict[str, Any]],
    svg_output: str = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">'
        '<rect width="100" height="100" fill="blue"/></svg>'
    ),
):
    class FakeSVGGenerator:
        def __init__(
            self,
            model_path: str,
            name: str,
            context_length: int = 4096,
            temperature: float = 0.7,
            top_p: float = 0.9,
            device: str = "cpu",
            prompt_style: str = "chat",
        ) -> None:
            self.name = name
            self.model_path = model_path
            self.prompt_style = prompt_style
            self.temperature = temperature
            created.append(
                {
                    "model_path": model_path,
                    "name": name,
                    "context_length": context_length,
                    "temperature": temperature,
                    "top_p": top_p,
                    "device": device,
                    "prompt_style": prompt_style,
                }
            )

        def generate(self, prompt: str, width: int = 512, height: int = 512) -> str:
            return svg_output

    return FakeSVGGenerator


def test_get_ensemble_none_uses_svg_code_generator_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[dict[str, Any]] = []
    checked = _patch_model_exists(monkeypatch, {"models/svg-code-generator.Q4_K_M.gguf"})
    monkeypatch.setattr(generator, "LLAMA_CPP_AVAILABLE", True)
    monkeypatch.setattr(generator, "SVGGenerator", _make_fake_svg_generator(created))

    ensemble = generator._get_ensemble(None)

    assert checked == ["models/svg-code-generator.Q4_K_M.gguf"]
    assert created == [
        {
            "model_path": "models/svg-code-generator.Q4_K_M.gguf",
            "name": "svg_code_generator",
            "context_length": 4096,
            "temperature": 0.2,
            "top_p": 0.9,
            "device": "cpu",
            "prompt_style": "completion",
        }
    ]
    assert isinstance(ensemble, generator.SVGGeneratorEnsemble)
    assert len(ensemble.generators) == 1
    assert ensemble.generators[0].name == "svg_code_generator"


def test_get_ensemble_none_raises_when_fallback_model_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[dict[str, Any]] = []
    checked = _patch_model_exists(monkeypatch, set())
    monkeypatch.setattr(generator, "LLAMA_CPP_AVAILABLE", True)
    monkeypatch.setattr(generator, "SVGGenerator", _make_fake_svg_generator(created))

    with pytest.raises(RuntimeError, match="No SVG generators available"):
        generator._get_ensemble(None)

    assert checked == ["models/svg-code-generator.Q4_K_M.gguf"]
    assert created == []
    assert generator._ensemble is None


def test_get_ensemble_raises_when_llama_cpp_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generator, "LLAMA_CPP_AVAILABLE", False)

    with pytest.raises(RuntimeError, match="llama-cpp-python not installed"):
        generator._get_ensemble(None)


def test_resolve_models_config_none_loads_models_yaml() -> None:
    resolved = generator._resolve_models_config(None)

    assert resolved["svg_generators"] == [
        {
            "name": "svg_code_generator",
            "type": "svg_generation",
            "framework": "gguf",
            "path": "models/svg-code-generator.Q4_K_M.gguf",
            "context_length": 4096,
            "prompt_style": "completion",
            "temperature": 0.2,
            "top_p": 0.9,
            "device": "cpu",
        }
    ]


def test_resolve_models_config_returns_explicit_config_unchanged() -> None:
    explicit = {"svg_generators": [{"name": "custom", "path": "models/custom.gguf"}]}
    empty: dict[str, Any] = {}

    assert generator._resolve_models_config(explicit) is explicit
    assert generator._resolve_models_config(empty) is empty


def test_resolve_models_config_none_returns_empty_dict_on_load_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_load_config(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise OSError("config read failed")

    monkeypatch.setattr(project_config, "load_config", failing_load_config)

    assert generator._resolve_models_config(None) == {}


def test_refine_svg_none_config_passes_loaded_svg_generators_to_ensemble(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[dict[str, Any]] = []
    passed_configs: list[Any] = []
    expected_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">'
        '<rect width="100" height="100" fill="blue"/></svg>'
    )
    _patch_model_exists(monkeypatch, {"models/svg-code-generator.Q4_K_M.gguf"})
    monkeypatch.setattr(generator, "LLAMA_CPP_AVAILABLE", True)
    monkeypatch.setattr(generator, "SVGGenerator", _make_fake_svg_generator(created, expected_svg))

    real_get_ensemble = generator._get_ensemble

    def spy_get_ensemble(cfg: dict[str, Any] | None = None) -> generator.SVGGeneratorEnsemble:
        passed_configs.append(cfg)
        return real_get_ensemble(cfg)

    monkeypatch.setattr(generator, "_get_ensemble", spy_get_ensemble)

    result = asyncio.run(generator.refine_svg("<svg/>", "make it blue", config=None))

    assert len(passed_configs) == 1
    assert passed_configs[0] is not None
    assert passed_configs[0]["svg_generators"][0]["path"] == "models/svg-code-generator.Q4_K_M.gguf"
    assert passed_configs[0]["svg_generators"][0]["prompt_style"] == "completion"
    assert passed_configs[0]["svg_generators"][0]["temperature"] == 0.2
    assert len(created) == 1
    assert created[0]["model_path"] == "models/svg-code-generator.Q4_K_M.gguf"
    assert created[0]["prompt_style"] == "completion"
    assert created[0]["temperature"] == 0.2
    assert result == {
        "success": True,
        "svg": expected_svg,
        "generator": "svg_code_generator",
        "quality": 1.0,
    }


def test_refine_svg_none_config_uses_yaml_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[dict[str, Any]] = []
    checked = _patch_model_exists(monkeypatch, {"models/from-yaml.gguf"})
    monkeypatch.setattr(
        project_config,
        "load_config",
        lambda *_args, **_kwargs: {
            "models": {
                "svg_generators": [
                    {
                        "name": "yaml_svg",
                        "path": "models/from-yaml.gguf",
                        "context_length": 2048,
                        "temperature": 0.15,
                        "top_p": 0.85,
                        "device": "cpu",
                        "prompt_style": "completion",
                    }
                ]
            }
        },
    )
    monkeypatch.setattr(generator, "LLAMA_CPP_AVAILABLE", True)
    monkeypatch.setattr(generator, "SVGGenerator", _make_fake_svg_generator(created))

    result = asyncio.run(generator.refine_svg("<svg/>", "add circle", config=None))

    assert checked == ["models/from-yaml.gguf"]
    assert created == [
        {
            "model_path": "models/from-yaml.gguf",
            "name": "yaml_svg",
            "context_length": 2048,
            "temperature": 0.15,
            "top_p": 0.85,
            "device": "cpu",
            "prompt_style": "completion",
        }
    ]
    assert result["success"] is True
    assert result["generator"] == "yaml_svg"


def test_get_memory_none_in_shroot_checks_nemotron_parse_f16_gguf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checked = _patch_model_exists(
        monkeypatch,
        {
            "models/qwen3-embedding-0.6b.onnx",
            "models/nemotron-3.5-rerank-1b.onnx",
            "models/nemotron-parse-f16.gguf",
        },
    )
    created_dirs = _patch_vector_db_mkdir(monkeypatch)
    monkeypatch.setattr(vector_store, "IN_SHROOT", True)
    monkeypatch.setattr(vector_store, "CHROMA_AVAILABLE", True)

    embedder_calls: list[tuple[str, str]] = []
    reranker_calls: list[tuple[str, str]] = []
    parser_calls: list[tuple[str, str]] = []
    memory_calls: list[tuple[str, Any, Any, Any]] = []

    class FakeEmbeddingModel:
        def __init__(self, model_path: str, device: str = "cpu") -> None:
            embedder_calls.append((model_path, device))

    class FakeRerankerModel:
        def __init__(self, model_path: str, device: str = "cpu") -> None:
            reranker_calls.append((model_path, device))

    class FakeParserModel:
        def __init__(self, model_path: str, device: str = "cpu") -> None:
            parser_calls.append((model_path, device))

    class FakeVectorMemory:
        def __init__(self, db_path: str, embedder: Any, reranker: Any = None, parser: Any = None) -> None:
            memory_calls.append((db_path, embedder, reranker, parser))

    monkeypatch.setattr(vector_store, "EmbeddingModel", FakeEmbeddingModel)
    monkeypatch.setattr(vector_store, "RerankerModel", FakeRerankerModel)
    monkeypatch.setattr(vector_store, "ParserModel", FakeParserModel)
    monkeypatch.setattr(vector_store, "VectorMemory", FakeVectorMemory)

    mem = vector_store._get_memory(None)

    assert created_dirs == ["data/vector_db"]
    assert checked == [
        "models/qwen3-embedding-0.6b.onnx",
        "models/nemotron-3.5-rerank-1b.onnx",
        "models/nemotron-parse-f16.gguf",
    ]
    assert embedder_calls == [("models/qwen3-embedding-0.6b.onnx", "cpu")]
    assert reranker_calls == [("models/nemotron-3.5-rerank-1b.onnx", "cpu")]
    assert parser_calls == [("models/nemotron-parse-f16.gguf", "cpu")]
    assert isinstance(mem, FakeVectorMemory)
    assert mem is vector_store._memory
    assert memory_calls == [
        ("data/vector_db", vector_store._embedder, vector_store._reranker, vector_store._parser)
    ]


def test_get_memory_none_in_shroot_handles_missing_models(monkeypatch: pytest.MonkeyPatch) -> None:
    checked = _patch_model_exists(monkeypatch, set())
    created_dirs = _patch_vector_db_mkdir(monkeypatch)
    monkeypatch.setattr(vector_store, "IN_SHROOT", True)
    monkeypatch.setattr(vector_store, "CHROMA_AVAILABLE", True)

    embedder_calls: list[tuple[str, str]] = []
    reranker_calls: list[tuple[str, str]] = []
    parser_calls: list[tuple[str, str]] = []
    memory_calls: list[tuple[str, Any, Any, Any]] = []

    class FakeEmbeddingModel:
        def __init__(self, model_path: str, device: str = "cpu") -> None:
            embedder_calls.append((model_path, device))

    class FakeRerankerModel:
        def __init__(self, model_path: str, device: str = "cpu") -> None:
            reranker_calls.append((model_path, device))

    class FakeParserModel:
        def __init__(self, model_path: str, device: str = "cpu") -> None:
            parser_calls.append((model_path, device))

    class FakeVectorMemory:
        def __init__(self, db_path: str, embedder: Any, reranker: Any = None, parser: Any = None) -> None:
            memory_calls.append((db_path, embedder, reranker, parser))

    monkeypatch.setattr(vector_store, "EmbeddingModel", FakeEmbeddingModel)
    monkeypatch.setattr(vector_store, "RerankerModel", FakeRerankerModel)
    monkeypatch.setattr(vector_store, "ParserModel", FakeParserModel)
    monkeypatch.setattr(vector_store, "VectorMemory", FakeVectorMemory)

    mem = vector_store._get_memory(None)

    assert created_dirs == ["data/vector_db"]
    assert checked == [
        "models/qwen3-embedding-0.6b.onnx",
        "models/nemotron-3.5-rerank-1b.onnx",
        "models/nemotron-parse-f16.gguf",
    ]
    assert embedder_calls == []
    assert reranker_calls == []
    assert parser_calls == []
    assert isinstance(vector_store._embedder, vector_store.MockEmbedder)
    assert vector_store._reranker is None
    assert vector_store._parser is None
    assert isinstance(mem, FakeVectorMemory)
    assert memory_calls == [("data/vector_db", vector_store._embedder, None, None)]


def test_get_memory_none_outside_shroot_uses_mock_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    checked = _patch_model_exists(monkeypatch, {"models/nemotron-parse-f16.gguf"})
    created_dirs = _patch_vector_db_mkdir(monkeypatch)
    monkeypatch.setattr(vector_store, "IN_SHROOT", False)
    monkeypatch.setattr(vector_store, "CHROMA_AVAILABLE", True)

    def unexpected_call(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Shroot model/DB constructors must not run when IN_SHROOT is False")

    monkeypatch.setattr(vector_store, "EmbeddingModel", unexpected_call)
    monkeypatch.setattr(vector_store, "RerankerModel", unexpected_call)
    monkeypatch.setattr(vector_store, "ParserModel", unexpected_call)
    monkeypatch.setattr(vector_store, "VectorMemory", unexpected_call)

    mem = vector_store._get_memory(None)

    assert created_dirs == ["data/vector_db"]
    assert checked == []
    assert isinstance(mem, vector_store.MockVectorMemory)
    assert isinstance(vector_store._embedder, vector_store.MockEmbedder)
    assert vector_store._reranker is None
    assert vector_store._parser is None
