"""Unit tests covering fixed merge regressions across orchestrator, svg_gen, memory, and scripts."""

from __future__ import annotations

import asyncio
import hashlib
import io
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import config as project_config
from memory.vector_store import MockVectorMemory
from orchestrator.main import VisualOrchestrator
from orchestrator.tools import Tool, ToolRegistry, ToolResult, _validate_arguments
from scripts import download_models
from svg_gen import generator


@pytest.fixture(autouse=True)
def _reset_svg_ensemble(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generator, "_ensemble", None)


class _FakeHTTPResponse:
    def __init__(self, payload: bytes) -> None:
        self._buf = io.BytesIO(payload)
        self.headers = {"Content-Length": str(len(payload))}

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False


def test_chat_should_return_tool_names_without_key_error_when_llm_is_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(VisualOrchestrator, "_init_llm", lambda self: None)
    orch = VisualOrchestrator()
    assert orch._llm is None

    reply = asyncio.run(orch.chat("hello"))

    expected_names = [
        "detect_objects",
        "generate_svg",
        "refine_svg",
        "convert_2d_to_3d",
        "query_memory",
        "store_memory",
    ]
    assert reply == (
        f"Orchestrator LLM not available. Available tools: {expected_names}\n"
        "Message: hello"
    )


def test_handle_tool_calls_phi3_should_execute_two_sequential_calls_and_skip_non_dict_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(VisualOrchestrator, "_init_llm", lambda self: None)
    orch = VisualOrchestrator()

    executed: list[tuple[str, dict[str, Any]]] = []

    async def first_tool(value: str) -> dict[str, Any]:
        executed.append(("first_tool", {"value": value}))
        return {"step": 1, "echo": value}

    async def second_tool(nested: dict[str, Any]) -> dict[str, Any]:
        executed.append(("second_tool", {"nested": nested}))
        return {"step": 2, "nested": nested}

    orch.tool_registry.register(
        Tool(
            name="first_tool",
            description="First test tool",
            function=first_tool,
            parameters={
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "required": ["value"],
            },
        )
    )
    orch.tool_registry.register(
        Tool(
            name="second_tool",
            description="Second test tool",
            function=second_tool,
            parameters={
                "type": "object",
                "properties": {"nested": {"type": "object"}},
                "required": ["nested"],
            },
        )
    )

    prompts_seen: list[str] = []

    def fake_llm(prompt: str, **_kwargs: Any) -> dict[str, Any]:
        prompts_seen.append(prompt)
        return {"choices": [{"text": "All done<|end|>"}]}

    orch._llm = fake_llm
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "run"}]
    llm_output = (
        'TOOL_CALL: {"name": "first_tool", "arguments": {"value": "alpha"}}\n'
        "TOOL_CALL: []\n"
        'TOOL_CALL: {"name": "second_tool", "arguments": {"nested": {"k": 2}}}'
    )

    result = asyncio.run(orch._handle_tool_calls_phi3(llm_output, messages))

    assert result == "All done"
    assert executed == [
        ("first_tool", {"value": "alpha"}),
        ("second_tool", {"nested": {"k": 2}}),
    ]
    assert messages[2:] == [
        {"role": "user", "content": 'Tool result (first_tool): {"step": 1, "echo": "alpha"}'},
        {"role": "user", "content": "Tool error (None): Tool call payload must be a JSON object"},
        {"role": "user", "content": 'Tool result (second_tool): {"step": 2, "nested": {"k": 2}}'},
    ]
    assert len(prompts_seen) == 1


def test_handle_tool_calls_phi3_should_handle_non_dict_payload_without_unbound_local_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(VisualOrchestrator, "_init_llm", lambda self: None)
    orch = VisualOrchestrator()
    orch._llm = lambda _prompt, **_kwargs: {"choices": [{"text": "recovered<|end|>"}]}

    messages = [{"role": "user", "content": "hi"}]
    result = asyncio.run(orch._handle_tool_calls_phi3("TOOL_CALL: []", messages))

    assert result == "recovered"
    assert messages[1:] == [
        {"role": "user", "content": "Tool error (None): Tool call payload must be a JSON object"}
    ]


def test_audio_understand_tool_schema_should_require_question(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "audio_enabled.yaml"
    cfg_path.write_text("pipeline:\n  enable_audio: true\n", encoding="utf-8")

    monkeypatch.setattr(VisualOrchestrator, "_init_llm", lambda self: None)
    orch = VisualOrchestrator(config_path=cfg_path)

    tool = orch.tool_registry.get("audio_understand")
    assert tool is not None
    assert tool.parameters["required"] == ["audio_path", "question"]
    assert tool.parameters["properties"]["question"]["type"] == "string"

    asr_tool = orch.tool_registry.get("asr_transcribe")
    assert asr_tool is not None
    assert asr_tool.parameters["required"] == ["audio_path"]

    missing_question = asyncio.run(
        orch.tool_registry.execute("audio_understand", {"audio_path": "clip.wav"})
    )
    assert missing_question == ToolResult(
        success=False,
        data=None,
        error="Missing required parameter: question",
    )


def test_detect_objects_tool_schema_should_allow_config_object(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(VisualOrchestrator, "_init_llm", lambda self: None)
    orch = VisualOrchestrator()

    tool = orch.tool_registry.get("detect_objects")
    assert tool is not None
    assert tool.parameters["properties"]["config"] == {
        "type": "object",
        "description": "Optional detector model configuration",
    }
    assert "config" not in tool.parameters["required"]
    assert _validate_arguments(tool, {"image_path": "img.png", "config": {"confidence": 0.4}}) == []
    assert _validate_arguments(tool, {"image_path": "img.png", "config": "bad"}) == [
        "Parameter config must be of type object"
    ]


def test_tool_registry_execute_should_return_failure_when_arguments_not_a_dict() -> None:
    registry = ToolRegistry()
    called = False

    async def noop(**_kwargs: Any) -> dict[str, Any]:
        nonlocal called
        called = True
        return {"ok": True}

    registry.register(
        Tool(
            name="t",
            description="test",
            function=noop,
            parameters={"type": "object", "properties": {}, "required": []},
        )
    )

    result = asyncio.run(registry.execute("t", ["not-a-dict"]))  # type: ignore[arg-type]

    assert result == ToolResult(
        success=False,
        data=None,
        error="Tool arguments must be an object",
    )
    assert called is False


def test_tool_registry_execute_should_fail_svg_contract_when_svg_is_empty() -> None:
    registry = ToolRegistry()

    async def empty_svg(**_kwargs: Any) -> ToolResult:
        return ToolResult(success=True, data={"svg": ""})

    async def valid_svg(**_kwargs: Any) -> ToolResult:
        return ToolResult(success=True, data={"svg": "<svg/>"})

    registry.register(
        Tool(
            name="svg_empty",
            description="empty svg",
            function=empty_svg,
            parameters={"type": "object", "properties": {}, "required": []},
            output_contract={"kind": "svg"},
        )
    )
    registry.register(
        Tool(
            name="svg_valid",
            description="valid svg",
            function=valid_svg,
            parameters={"type": "object", "properties": {}, "required": []},
            output_contract={"kind": "svg"},
        )
    )

    empty_result = asyncio.run(registry.execute("svg_empty", {}))
    valid_result = asyncio.run(registry.execute("svg_valid", {}))

    assert empty_result == ToolResult(
        success=False,
        data={"svg": ""},
        error="SVG output is empty",
    )
    assert valid_result == ToolResult(
        success=True,
        data={"svg": "<svg/>"},
        error=None,
    )


def test_refine_svg_should_return_failure_when_generator_returns_empty_string(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model_file = tmp_path / "svg-code-generator.Q4_K_M.gguf"
    model_file.write_bytes(b"gguf")

    monkeypatch.setattr(
        project_config,
        "load_config",
        lambda *_args, **_kwargs: {
            "models": {
                "svg_generators": [
                    {"name": "svg_code_generator", "path": str(model_file)}
                ]
            }
        },
    )
    monkeypatch.setattr(generator, "LLAMA_CPP_AVAILABLE", True)
    monkeypatch.setattr(generator, "Llama", lambda **_kwargs: object())
    monkeypatch.setattr(generator.SVGGenerator, "generate", lambda self, prompt, width=512, height=512: "")

    result = asyncio.run(generator.refine_svg("<svg/>", "fix"))

    assert result == {
        "success": False,
        "error": "SVG generator returned empty output",
        "svg": "<svg/>",
    }


def test_resolve_models_config_should_handle_none_models_and_os_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(project_config, "load_config", lambda *_args, **_kwargs: {"models": None})
    assert generator._resolve_models_config(None) == {"models": None}

    def raise_os_error(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise OSError("config unreadable")

    monkeypatch.setattr(project_config, "load_config", raise_os_error)
    assert generator._resolve_models_config(None) == {}


def test_mock_vector_memory_add_should_not_mutate_caller_metadata() -> None:
    mem = MockVectorMemory()
    meta = {"source": "unit-test", "tag": "svg"}

    entry_id = mem.add("hi", meta)

    assert entry_id == "mock_1"
    assert meta == {"source": "unit-test", "tag": "svg"}
    assert "timestamp" not in meta
    assert len(mem.entries) == 1
    assert mem.entries[0]["id"] == "mock_1"
    assert mem.entries[0]["content"] == "hi"
    assert mem.entries[0]["metadata"]["source"] == "unit-test"
    assert mem.entries[0]["metadata"]["tag"] == "svg"
    assert isinstance(mem.entries[0]["metadata"]["timestamp"], float)


def test_download_file_should_remove_part_and_not_create_dest_on_sha256_mismatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    payload = b"corrupted model bytes"
    monkeypatch.setattr(
        download_models,
        "urlopen",
        lambda _req, timeout=60: _FakeHTTPResponse(payload),
    )

    dest = tmp_path / "model.onnx"
    part = tmp_path / ".model.onnx.part"

    ok = download_models.download_file(
        "https://example.invalid/model.onnx",
        dest,
        expected_sha256="0" * 64,
    )

    assert ok is False
    assert not dest.exists()
    assert not part.exists()


def test_download_file_should_save_dest_and_remove_part_on_sha256_match(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    payload = b"valid model bytes"
    expected_sha = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(
        download_models,
        "urlopen",
        lambda _req, timeout=60: _FakeHTTPResponse(payload),
    )

    dest = tmp_path / "model.onnx"
    part = tmp_path / ".model.onnx.part"

    ok = download_models.download_file(
        "https://example.invalid/model.onnx",
        dest,
        expected_sha256=expected_sha,
    )

    assert ok is True
    assert dest.read_bytes() == payload
    assert not part.exists()


@pytest.mark.parametrize("target_bytes", [None, b"wrong target bytes"])
def test_download_folder_should_delete_cloned_dir_and_return_false_on_missing_or_mismatched_target(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    target_bytes: bytes | None,
) -> None:
    def fake_run(cmd: list[str], capture_output: bool = True, text: bool = True) -> subprocess.CompletedProcess[str]:
        clone_dir = Path(cmd[3])
        clone_dir.mkdir(parents=True, exist_ok=True)
        (clone_dir / "triposplat_flow.onnx").write_bytes(b"graph")
        if target_bytes is not None:
            (clone_dir / "triposplat_flow.onnx.data").write_bytes(target_bytes)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    dest = tmp_path / "triposplat_onnx"
    ok = download_models.download_folder(
        "https://example.invalid/triposplat",
        dest,
        expected_sha256="a" * 64,
        verify_target="triposplat_flow.onnx.data",
    )

    assert ok is False
    assert not dest.exists()


def test_verify_should_return_exit_code_1_when_model_is_missing_or_mismatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    expected_sha = hashlib.sha256(b"good weights").hexdigest()
    monkeypatch.setattr(
        download_models,
        "MODELS",
        {
            "m.gguf": {
                "url": "https://example.invalid/m.gguf",
                "sha256": expected_sha,
                "category": "critical",
                "description": "test model",
            }
        },
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["download_models.py", "--models-dir", str(tmp_path), "--verify"],
    )

    missing_code = download_models.main()
    missing_out = capsys.readouterr().out
    assert missing_code == 1
    assert "m.gguf: MISSING" in missing_out

    model_path = tmp_path / "m.gguf"
    model_path.write_bytes(b"bad weights")
    mismatch_code = download_models.main()
    mismatch_out = capsys.readouterr().out
    assert mismatch_code == 1
    assert "m.gguf: MISMATCH" in mismatch_out

    model_path.write_bytes(b"good weights")
    ok_code = download_models.main()
    ok_out = capsys.readouterr().out
    assert ok_code == 0
    assert "m.gguf: OK" in ok_out
