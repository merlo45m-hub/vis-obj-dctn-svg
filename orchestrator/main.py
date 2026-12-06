"""
Visual Orchestrator - Main pipeline coordinator
Routes tasks between detection, SVG generation, 2D→3D, memory, and audio layers.
"""

import asyncio
import json
import logging
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Callable, Awaitable

import yaml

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
    Uses Inkling-2-Mini as the reasoning engine for tool use and routing.
    """

    def __init__(self, config_path: Optional[Path] = None):
        self.config = self._load_config(config_path)
        self.tool_registry = ToolRegistry()
        self._setup_tools()
        self._session_memory: Dict[str, Any] = {}
        self._running = False

    def _load_config(self, config_path: Optional[Path]) -> Dict[str, Any]:
        if config_path and config_path.exists():
            with open(config_path) as f:
                return yaml.safe_load(f)
        # Default config
        return {
            "runtime": {"device": "cpu", "num_threads": 4},
            "pipeline": {"default_confidence": 0.3, "enable_3d": True, "enable_memory": True, "enable_audio": False},
            "memory": {"vector_db_path": "data/vector_db", "retrieval_top_k": 5},
        }

    def _setup_tools(self):
        """Register all available tools for the orchestrator."""
        from ..detection import detect_objects
        from ..svg_gen import generate_svg, refine_svg
        from ..to3d import convert_2d_to_3d
        from ..memory import query_memory, store_memory
        from ..audio import tts_speak, asr_transcribe, audio_understand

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
            description="Convert 2D image/SVG to 3D model using TripoSR",
            function=convert_2d_to_3d,
            parameters={
                "type": "object",
                "properties": {
                    "input_path": {"type": "string", "description": "Path to 2D image or SVG"},
                    "output_format": {"type": "string", "enum": ["glb", "obj", "ply"], "default": "glb"},
                    "num_views": {"type": "integer", "default": 4},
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
                    "required": ["audio_path"],
                },
            ))

    async def run_pipeline(self, image_path: str, prompt: Optional[str] = None,
                          enable_3d: bool = None, enable_memory: bool = None) -> PipelineResult:
        """
        Run the full pipeline: Detect → Generate SVG → (optional) 2D→3D → (optional) Memory
        """
        task_id = str(uuid.uuid4())[:8]
        logger.info(f"Starting pipeline {task_id} for {image_path}")

        enable_3d = enable_3d if enable_3d is not None else self.config["pipeline"].get("enable_3d", True)
        enable_memory = enable_memory if enable_memory is not None else self.config["pipeline"].get("enable_memory", True)

        intermediate = {}
        final_data = {}

        try:
            # Step 1: Object Detection
            logger.info(f"[{task_id}] Step 1: Object Detection")
            det_result = await self.tool_registry.execute("detect_objects", {
                "image_path": image_path,
                "confidence": self.config["pipeline"].get("default_confidence", 0.3),
                "max_detections": self.config["pipeline"].get("max_detections", 10),
            })
            if not det_result.success:
                return PipelineResult(task_id, False, error=f"Detection failed: {det_result.error}")
            intermediate["detection"] = det_result.data
            detections = det_result.data.get("detections", [])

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
            final_data["svg"] = svg_content

            # Step 4: Optional 2D→3D
            if enable_3d:
                logger.info(f"[{task_id}] Step 3: 2D→3D Conversion")
                # Save SVG temporarily for 3D conversion
                svg_path = f"tmp/pipeline_{task_id}.svg"
                Path(svg_path).parent.mkdir(parents=True, exist_ok=True)
                Path(svg_path).write_text(svg_content)

                to3d_result = await self.tool_registry.execute("convert_2d_to_3d", {
                    "input_path": svg_path,
                    "output_format": "glb",
                    "num_views": 4,
                })
                if to3d_result.success:
                    intermediate["to3d"] = to3d_result.data
                    final_data["model_3d"] = to3d_result.data.get("output_path")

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
        """Build a comprehensive prompt for SVG generation from detections."""
        parts = []
        if user_prompt:
            parts.append(f"User request: {user_prompt}")

        if detections:
            obj_descriptions = []
            for det in detections:
                label = det.get("class_name", "object")
                conf = det.get("confidence", 0)
                bbox = det.get("bbox", [])
                obj_descriptions.append(f"{label} (confidence: {conf:.2f}, bbox: {bbox})")
            parts.append(f"Detected objects: {', '.join(obj_descriptions)}")
            parts.append("Create an SVG illustration showing these objects with accurate positions and proportions.")
        else:
            parts.append("No objects detected. Create an artistic SVG based on the user request.")

        return "\n".join(parts)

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
        Chat interface using the orchestrator LLM (Inkling-2-Mini).
        This would integrate with the GGUF model for reasoning and tool use.
        """
        # TODO: Integrate with llama.cpp / Inkling-2-Mini for actual LLM reasoning
        # For now, return a structured response indicating what would happen
        tools = self.get_available_tools()
        return f"Orchestrator received: {message}\nAvailable tools: {[t['name'] for t in tools]}\nContext: {context}"

    def shutdown(self):
        """Clean up resources."""
        self._running = False
        logger.info("Orchestrator shutdown complete")