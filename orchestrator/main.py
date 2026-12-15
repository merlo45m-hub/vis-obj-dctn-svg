"""
Visual Orchestrator - Main pipeline coordinator
Routes tasks between detection, SVG generation, 2D→3D, memory, and audio layers.
"""

import json
import logging
import re
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional

try:
    from llama_cpp import Llama
    LLAMA_CPP_AVAILABLE = True
except ImportError:
    LLAMA_CPP_AVAILABLE = False
    Llama = None

from .tools import ToolRegistry, Tool, ToolResult

logger = logging.getLogger(__name__)


class TaskType(Enum):
    DETECT = "detect"
    GENERATE_SVG = "generate_svg"
    CONVERT_2D_TO_3D = "convert_2d_to_3d"
    QUERY_MEMORY = "query_memory"
    STORE_MEMORY = "store_memory"
    TTS = "tts"
    ASR = "asr"
    AUDIO_UNDERSTAND = "audio_understand"


@dataclass
class Task:
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    type: TaskType = TaskType.DETECT
    input_data: Any = None
    parameters: Dict[str, Any] = field(default_factory=dict)
    context: Dict[str, Any] = field(default_factory=dict)
    priority: int = 0
    created_at: float = 0.0


@dataclass
class PipelineResult:
    task_id: str
    success: bool
    data: Any = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    intermediate_results: Dict[str, Any] = field(default_factory=dict)


class VisualOrchestrator:
    """
    Main orchestrator that coordinates all models in the pipeline.
    Uses Sico-GUI-2B as the reasoning engine for tool use and routing.
    """

    def __init__(self, config_path: Optional[Path] = None):
        self.config = self._load_config(config_path)
        self.tool_registry = ToolRegistry()
        self._setup_tools()
        self._session_memory: Dict[str, Any] = {}
        self._running = False
        self._llm = None
        self._init_llm()

    def _load_config(self, config_path: Optional[Path]) -> Dict[str, Any]:
        from config import load_config
        return load_config(config_path)

    def _init_llm(self):
        """Initialize Sico-GUI-2B LLM for reasoning."""
        if not LLAMA_CPP_AVAILABLE:
            logger.warning("llama-cpp-python not available, LLM reasoning disabled")
            return

        llm_config = self.config.get("models", {}).get("orchestrator", {})
        model_path = llm_config.get("path", "models/sico-gui-2b.Q4_K_M.gguf")

        if not Path(model_path).exists():
            logger.warning(f"Orchestrator model not found: {model_path}")
            return

        try:
            n_gpu_layers = -1 if llm_config.get("device") in ("cuda", "metal") else 0
            # Use smaller context for faster loading on CPU
            n_ctx = llm_config.get("context_length", 4096)
            self._llm = Llama(
                model_path=model_path,
                n_ctx=n_ctx,
                n_gpu_layers=n_gpu_layers,
                verbose=False,
            )
            logger.info(f"Sico-GUI-2B LLM loaded from {model_path} (ctx={n_ctx})")
        except Exception as e:
            logger.warning(f"Failed to load orchestrator LLM: {e}")

    def _setup_tools(self):
        """Register all available tools for the orchestrator."""
        from detection import detect_objects
        from svg_gen import generate_svg, refine_svg
        from to3d import convert_2d_to_3d
        from memory import query_memory, store_memory
        from audio import tts_speak, asr_transcribe, audio_understand

        self.tool_registry.register(Tool(
            name="detect_objects",
            description="Detect objects in an image using YOLOv10n",
            function=detect_objects,
            parameters={
                "type": "object",
                "properties": {
                    "image_path": {"type": "string", "description": "Path to input image"},
                    "confidence": {"type": "number", "default": 0.3},
                    "max_detections": {"type": "integer", "default": 10},
                    "config": {"type": "object", "description": "Optional detector model configuration"},
                },
                "required": ["image_path"],
            },
        ))

        self.tool_registry.register(Tool(
            name="generate_svg",
            description="Generate SVG from description or detected objects",
            function=generate_svg,
            parameters={
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "Text prompt or object descriptions"},
                    "style": {"type": "string", "enum": ["metal", "unlimited", "auto"], "default": "auto"},
                    "width": {"type": "integer", "default": 512},
                    "height": {"type": "integer", "default": 512},
                },
                "required": ["prompt"],
            },
        ))

        self.tool_registry.register(Tool(
            name="refine_svg",
            description="Refine/improve an existing SVG",
            function=refine_svg,
            parameters={
                "type": "object",
                "properties": {
                    "svg_content": {"type": "string", "description": "SVG to refine"},
                    "instructions": {"type": "string", "description": "Refinement instructions"},
                },
                "required": ["svg_content", "instructions"],
            },
        ))

        self.tool_registry.register(Tool(
            name="convert_2d_to_3d",
            description="Convert 2D image/SVG to 3D model (scutta code-based CSG by default; Tripo reconstruction opt-in)",
            function=convert_2d_to_3d,
            parameters={
                "type": "object",
                "properties": {
                    "input_path": {"type": "string", "description": "Path to 2D image or SVG"},
                    "output_format": {"type": "string", "enum": ["glb", "obj", "ply"], "default": "glb"},
                    "num_views": {"type": "integer", "default": 4},
                    "backend": {"type": "string", "enum": ["auto", "scutta", "triposr", "triposplat"], "default": "auto",
                                "description": "scutta = code-based watertight CSG; triposr/triposplat = reconstruction"},
                    "detections": {"type": "array", "description": "Optional pre-computed detections; when omitted, scutta detects from the input"},
                },
                "required": ["input_path"],
            },
        ))

        self.tool_registry.register(Tool(
            name="query_memory",
            description="Query vector memory for relevant context",
            function=query_memory,
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "top_k": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
        ))

        self.tool_registry.register(Tool(
            name="store_memory",
            description="Store information in vector memory",
            function=store_memory,
            parameters={
                "type": "object",
                "properties": {
                    "content": {"type": "string", "description": "Content to store"},
                    "metadata": {"type": "object", "description": "Optional metadata"},
                },
                "required": ["content"],
            },
        ))

        # Audio tools (optional)
        if self.config.get("pipeline", {}).get("enable_audio", False):
            self.tool_registry.register(Tool(
                name="tts_speak",
                description="Convert text to speech",
                function=tts_speak,
                parameters={
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "Text to speak"},
                        "voice": {"type": "string", "default": "default"},
                    },
                    "required": ["text"],
                },
            ))

            self.tool_registry.register(Tool(
                name="asr_transcribe",
                description="Transcribe audio to text",
                function=asr_transcribe,
                parameters={
                    "type": "object",
                    "properties": {
                        "audio_path": {"type": "string", "description": "Path to audio file"},
                    },
                    "required": ["audio_path"],
                },
            ))

            self.tool_registry.register(Tool(
                name="audio_understand",
                description="Understand audio content",
                function=audio_understand,
                parameters={
                    "type": "object",
                    "properties": {
                        "audio_path": {"type": "string", "description": "Path to audio file"},
                        "question": {"type": "string", "description": "Question about audio"},
                    },
                    "required": ["audio_path", "question"],
                },
            ))

    async def run_pipeline(self, image_path: str, prompt: Optional[str] = None,
                          enable_3d: bool = None, enable_memory: bool = None) -> PipelineResult:
        """
        Run the full pipeline: Detect → Generate SVG → (optional) 2D→3D → (optional) Memory
        """
        task_id = str(uuid.uuid4())[:8]
        logger.info(f"Starting pipeline {task_id} for {image_path}")

        pipeline_cfg = self.config.get("pipeline", {})
        enable_3d = enable_3d if enable_3d is not None else pipeline_cfg.get("enable_3d", True)
        enable_memory = enable_memory if enable_memory is not None else pipeline_cfg.get("enable_memory", True)

        intermediate = {}
        final_data = {}

        try:
            # Step 1: Object Detection
            logger.info(f"[{task_id}] Step 1: Object Detection")
            det_config = self.config.get("models", {}).get("detector", {})
            det_result = await self.tool_registry.execute("detect_objects", {
                "image_path": image_path,
                "confidence": pipeline_cfg.get("default_confidence", 0.3),
                "max_detections": pipeline_cfg.get("max_detections", 10),
                "config": det_config,
            })
            if not det_result.success:
                return PipelineResult(task_id, False, error=f"Detection failed: {det_result.error}")
            intermediate["detection"] = det_result.data
            detections = det_result.data.get("detections", [])
            if detections:
                summary = ", ".join(
                    f"{d.get('class_name', 'object')} ({d.get('confidence', 0):.2f})"
                    for d in detections
                )
                logger.info(f"[{task_id}] Detected {len(detections)} object(s): {summary}")
            else:
                logger.info(f"[{task_id}] No objects detected")

            # Step 2: Build SVG prompt from detections + user prompt
            svg_prompt = self._build_svg_prompt(prompt, detections)

            # Step 3: SVG Generation (ensemble)
            logger.info(f"[{task_id}] Step 2: SVG Generation")
            svg_result = await self.tool_registry.execute("generate_svg", {
                "prompt": svg_prompt,
                "style": "auto",
                "width": 512,
                "height": 512,
            })
            if not svg_result.success:
                return PipelineResult(task_id, False, error=f"SVG generation failed: {svg_result.error}")
            intermediate["svg_generation"] = svg_result.data
            svg_content = svg_result.data.get("svg", "")

            # Always persist the SVG so the demo has an artifact, with or
            # without 3D. The 3D stage reuses this path.
            svg_path = f"tmp/pipeline_{task_id}.svg"
            Path(svg_path).parent.mkdir(parents=True, exist_ok=True)
            Path(svg_path).write_text(svg_content, encoding="utf-8")

            # The contract is a valid SVG, not well-formed-looking text. Fail
            # loudly (like the 3D stage) instead of saving an unusable file.
            try:
                ET.fromstring(svg_content)
            except ET.ParseError as e:
                return PipelineResult(
                    task_id,
                    False,
                    error=f"SVG generation produced invalid XML: {e} (saved to {svg_path})",
                    intermediate_results=intermediate,
                )

            final_data["svg"] = svg_content
            final_data["svg_path"] = svg_path

            # Step 4: Optional 2D→3D
            if enable_3d:
                logger.info(f"[{task_id}] Step 3: 2D→3D Conversion")

                to3d_result = await self.tool_registry.execute("convert_2d_to_3d", {
                    "input_path": svg_path,
                    "output_format": "glb",
                    "num_views": 4,
                    "backend": "auto",
                    "detections": detections,
                })
                if to3d_result.success:
                    intermediate["to3d"] = to3d_result.data
                    final_data["model_3d"] = to3d_result.data.get("output_path")
                else:
                    logger.error(f"[{task_id}] 3D conversion failed: {to3d_result.error}")
                    return PipelineResult(
                        task_id,
                        False,
                        error=f"3D conversion failed: {to3d_result.error}",
                        intermediate_results=intermediate,
                    )

            # Step 5: Optional Memory Storage
            if enable_memory:
                logger.info(f"[{task_id}] Step 4: Storing to memory")
                memory_content = f"Pipeline {task_id}: {prompt or 'Image analysis'}. Detections: {len(detections)} objects. SVG generated."
                await self.tool_registry.execute("store_memory", {
                    "content": memory_content,
                    "metadata": {
                        "task_id": task_id,
                        "image_path": image_path,
                        "detections": len(detections),
                        "has_3d": enable_3d,
                    },
                })

            logger.info(f"Pipeline {task_id} completed successfully")
            return PipelineResult(task_id, True, data=final_data, intermediate_results=intermediate)

        except Exception as e:
            logger.exception(f"Pipeline {task_id} failed")
            return PipelineResult(task_id, False, error=str(e), intermediate_results=intermediate)

    def _build_svg_prompt(self, user_prompt: Optional[str], detections: List[Dict]) -> str:
        """Build a short scene prompt for the SVG model.

        The 0.5B SVG model degrades on verbose prompts (confidence/bbox
        coordinates, "create an illustration with accurate positions") and
        returns prose or a fragment instead of SVG. Keep it a short noun
        phrase: it works there, not at length.
        """
        labels = []
        for det in detections:
            label = str(det.get("class_name", "object")).lower()
            if label not in labels:
                labels.append(label)

        if user_prompt:
            scene = user_prompt.strip()
        elif labels:
            scene = "a " + " and ".join(labels)
        else:
            scene = "a simple abstract scene"
        return scene

    async def run_single_task(self, task: Task) -> PipelineResult:
        """Execute a single task using the tool registry."""
        if task.type == TaskType.DETECT:
            result = await self.tool_registry.execute("detect_objects", task.parameters)
        elif task.type == TaskType.GENERATE_SVG:
            result = await self.tool_registry.execute("generate_svg", task.parameters)
        elif task.type == TaskType.CONVERT_2D_TO_3D:
            result = await self.tool_registry.execute("convert_2d_to_3d", task.parameters)
        elif task.type == TaskType.QUERY_MEMORY:
            result = await self.tool_registry.execute("query_memory", task.parameters)
        elif task.type == TaskType.STORE_MEMORY:
            result = await self.tool_registry.execute("store_memory", task.parameters)
        elif task.type == TaskType.TTS:
            result = await self.tool_registry.execute("tts_speak", task.parameters)
        elif task.type == TaskType.ASR:
            result = await self.tool_registry.execute("asr_transcribe", task.parameters)
        elif task.type == TaskType.AUDIO_UNDERSTAND:
            result = await self.tool_registry.execute("audio_understand", task.parameters)
        else:
            return PipelineResult(task.id, False, error=f"Unknown task type: {task.type}")

        return PipelineResult(task.id, result.success, result.data, result.error, result.metadata)

    def get_available_tools(self) -> List[Dict[str, Any]]:
        """Get list of available tools for the LLM."""
        return self.tool_registry.get_tool_schemas()

    async def chat(self, message: str, context: Optional[Dict] = None) -> str:
        """
        Chat interface using Sico-GUI-2B for reasoning and tool use.
        Sico-GUI-2B uses Phi-3 chat format with TOOL_CALL format for tool calling.
        """
        if self._llm is None:
            tools = self.get_available_tools()
            return f"Orchestrator LLM not available. Available tools: {[t['function']['name'] for t in tools]}\nMessage: {message}"

        # Build system prompt with tool descriptions - explicit TOOL_CALL format
        tools = self.get_available_tools()
        tool_list = ", ".join([f"{t['function']['name']}({', '.join(t['function']['parameters'].get('properties', {}).keys())})" for t in tools])

        system_prompt = f"""You are a visual AI orchestrator that coordinates computer vision, SVG generation, and 3D reconstruction pipelines.

Available tools: {tool_list}

When you need to use a tool, respond with: TOOL_CALL: {{\"name\": \"tool_name\", \"arguments\": {{\"key\": \"value\"}}}}

Example: TOOL_CALL: {{\"name\": \"detect_objects\", \"arguments\": {{\"image_path\": \"test_image.jpg\"}}}}

After tool results are returned, provide a final response to the user."""

        # Build Phi-3 format prompt
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": message},
        ]

        prompt = self._format_phi3_prompt(messages)

        # Use higher temperature for tool calling to avoid empty responses
        # Don't use <|end|> as stop token - it causes "THINK" output
        response = self._llm(
            prompt,
            max_tokens=2048,
            temperature=0.7,
            top_p=0.95,
            stop=["<|user|>", "<|system|>"],
            echo=False,
        )

        text = response["choices"][0]["text"]
        logger.debug(f"LLM raw response: {repr(text[:200])}")

        # Check for tool calls in TOOL_CALL format
        if "TOOL_CALL:" in text:
            logger.debug("Tool call detected, calling handler")
            result = await self._handle_tool_calls_phi3(text, messages)
            logger.debug(f"Handler returned: {repr(result[:200])}")
            return result

        return text.strip()

    def _format_phi3_prompt(self, messages: List[Dict]) -> str:
        """Format messages for Phi-3 / Sico-GUI-2B chat template."""
        parts = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                parts.append(f"<|system|>\n{content}<|end|>")
            elif role == "user":
                parts.append(f"<|user|>\n{content}<|end|>")
            elif role == "assistant":
                parts.append(f"<|assistant|>\n{content}<|end|>")
            elif role == "tool":
                # Tool results are formatted as user messages in Phi-3
                parts.append(f"<|user|>\nTool result ({msg['name']}): {content}<|end|>")
        parts.append("<|assistant|>\n")
        return "\n".join(parts)

    async def _handle_tool_calls_phi3(self, text: str, messages: List[Dict]) -> str:
        """Parse and execute tool calls from TOOL_CALL format LLM response."""
        logger.debug(f"Handling tool calls from text: {repr(text[:200])}")
        decoder = json.JSONDecoder()
        for match in re.finditer(r'TOOL_CALL:\s*', text):
            tool_name = None
            raw_slice = text[match.end():]
            try:
                call, _ = decoder.raw_decode(raw_slice)
                if not isinstance(call, dict):
                    raise ValueError("Tool call payload must be a JSON object")
                tool_name = call.get("name")
                arguments = call.get("arguments", {})
                if not isinstance(tool_name, str) or not tool_name:
                    raise ValueError("Tool call missing string 'name'")
                if not isinstance(arguments, dict):
                    raise ValueError("Tool call 'arguments' must be an object")

                logger.info(f"Executing tool: {tool_name} with args: {arguments}")
                result = await self.tool_registry.execute(tool_name, arguments)
                logger.info(f"Tool result: success={result.success}, data={result.data}")

                tool_result = result.data if result.success else {"error": result.error}
                messages.append({"role": "user", "content": f"Tool result ({tool_name}): {json.dumps(tool_result)}"})

            except json.JSONDecodeError:
                logger.warning(f"Failed to parse tool call: {raw_slice[:200]}")
            except Exception as e:
                logger.error(f"Tool execution failed: {e}")
                messages.append({"role": "user", "content": f"Tool error ({tool_name}): {str(e)}"})

        # Get final response from LLM
        prompt = self._format_phi3_prompt(messages)
        logger.debug(f"Final prompt length: {len(prompt)}")
        logger.debug(f"Final prompt end: {repr(prompt[-300:])}")
        # Don't use stop tokens for final response - let LLM generate naturally
        response = self._llm(
            prompt,
            max_tokens=2048,
            temperature=0.3,
            top_p=0.95,
            stop=["<|user|>", "<|system|>"],
            echo=False,
        )

        final_text = response["choices"][0]["text"]
        logger.debug(f"Final LLM raw response: {repr(final_text[:200])}")
        # Remove any trailing <|end|> or other markers
        final_text = final_text.replace("<|end|>", "").strip()
        return final_text

    def shutdown(self):
        """Clean up resources."""
        self._running = False
        logger.info("Orchestrator shutdown complete")