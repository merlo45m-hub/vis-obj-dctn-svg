#!/usr/bin/env python3
"""
vis-obj-dctn-svg - Visual Object Detection, SVG Generation, 2D→3D Conversion
Main entry point for the pipeline.
"""

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from config import load_config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


async def run_pipeline(args):
    """Run the full detection → SVG → 3D pipeline."""
    from orchestrator import VisualOrchestrator

    config_path = Path(args.config) if args.config else None
    orchestrator = VisualOrchestrator(config_path)

    if not Path(args.image).exists():
        logger.error(f"Image not found: {args.image}")
        return 1

    logger.info(f"Running pipeline on {args.image}")
    result = await orchestrator.run_pipeline(
        image_path=args.image,
        prompt=args.prompt,
        enable_3d=not args.no_3d,
        enable_memory=not args.no_memory,
    )

    if result.success:
        logger.info("Pipeline completed successfully!")
        svg_path = result.data.get("svg_path")
        print(f"SVG: {svg_path}" if svg_path else "SVG: (not saved)")
        if result.data.get("model_3d"):
            print(f"3D Model: {result.data['model_3d']}")
    else:
        logger.error(f"Pipeline failed: {result.error}")
        return 1

    return 0


async def run_studio(args):
    from orchestrator.studio import StudioOrchestrator

    orchestrator = StudioOrchestrator(
        code_backend=args.backend,
        local_model_url=args.local_model_url,
        planner_provider=args.provider or ("local" if args.local_model else None),
        cloud_model_url=args.cloud_model_url,
        cloud_model_key=os.environ.get("CLOUD_MODEL_API_KEY"),
    )
    manifest = await orchestrator.run(
        image_path=args.image,
        prompt=args.prompt,
        enable_3d=not args.no_3d,
        enable_memory=not args.no_memory,
        output_format=args.format,
        backend=args.backend,
        output_dir=args.output_dir,
        use_local_model=args.local_model,
        provider=args.provider or ("local" if args.local_model else None),
        session_id=args.session_id,
        resume=args.resume,
        fallback_local=not args.no_fallback_local,
    )
    if args.json:
        print(json.dumps(manifest, indent=2))
    else:
        print(f"Studio {manifest['task_id']}: {'SUCCESS' if manifest['success'] else 'FAILED'}")
        for step in manifest["steps"]:
            print(f"  {step['name']}: {step['status']} ({step['duration_s']}s)")
        artifacts = manifest["artifacts"]
        if artifacts.get("svg_path"):
            print(f"  SVG: {artifacts['svg_path']} ({artifacts.get('svg_bytes')} bytes)")
        if artifacts.get("model_3d"):
            print(f"  3D: {artifacts['model_3d']} ({artifacts.get('model_3d_backend')})")
        if artifacts.get("model_route"):
            print(f"  Model route: {artifacts['model_route']}")
        if artifacts.get("preview_path"):
            print(f"  Preview: {artifacts['preview_path']}")
        if artifacts.get("project_log"):
            print(f"  Project log: {artifacts['project_log']}")
        for warning in manifest["warnings"]:
            print(f"  warning: {warning}")
        for error in manifest["errors"]:
            print(f"  error: {error}")
    return 0 if manifest["success"] else 1


async def run_detection(args):
    """Run object detection only."""
    from detection import detect_objects

    config = load_config(Path(args.config) if args.config else None)
    det_config = config.get("models", {}).get("detector", {})

    result = await detect_objects(args.image, confidence=args.confidence, max_detections=args.max_det, config=det_config)

    if result["success"]:
        print(f"Detected {result['count']} objects:")
        for det in result["detections"]:
            print(f"  - {det['class_name']}: {det['confidence']:.2f} {det['bbox']}")
    else:
        print(f"Error: {result['error']}")
        return 1

    return 0


async def run_studio_detect(args):
    """Run the first real slice through the manifest/execution contract."""
    from detection import detect_objects
    from orchestrator.contract import build_detect_manifest, execute_manifest
    from orchestrator.tools import Tool, ToolRegistry

    registry = ToolRegistry()
    registry.register(Tool(
        name="detect_objects",
        description="Detect objects in an image",
        function=detect_objects,
        parameters={
            "type": "object",
            "properties": {
                "image_path": {"type": "string"},
                "confidence": {"type": "number", "default": 0.25},
                "max_detections": {"type": "integer", "default": 10},
            },
            "required": ["image_path"],
        },
        output_contract={"kind": "json", "validate": "detections list and count"},
        adapter="production",
        fake_allowed=False,
    ))

    manifest = build_detect_manifest(
        args.image,
        args.out,
        confidence=args.confidence,
        max_detections=args.max_detections,
    )
    execution = await execute_manifest(manifest, registry, args.out)
    if args.json:
        print(json.dumps(execution, indent=2))
    else:
        print(f"Detect {execution['request_id']}: {'SUCCESS' if execution['success'] else 'FAILED'}")
        for step in execution["steps"]:
            print(f"  {step['tool']}: {step['status']} ({step['duration_s']}s)")
        for artifact in execution["artifacts"].values():
            print(f"  artifact: {artifact}")
        for error in execution["errors"]:
            print(f"  error: {error}")
    return 0 if execution["success"] else 1


async def run_detect_engine_manifest(args):
    """Run detection as a manifest module step, with engine fallback recorded."""
    from engines import default_registry
    from engines.modules.detection import DETECTION_MODULE, build_detection_tool_registry
    from orchestrator.contract import build_module_manifest, execute_manifest

    manifest = build_module_manifest(
        "detection",
        {
            "image_path": args.image,
            "confidence": args.confidence,
            "max_detections": args.max_detections,
        },
        args.out,
        DETECTION_MODULE.output_contract,
        "detections.json",
        request=f"Detect objects in {args.image}",
        intent="detect",
    )
    execution = await execute_manifest(
        manifest,
        build_detection_tool_registry(),
        args.out,
        engine_registry=default_registry(),
    )
    if args.json:
        print(json.dumps(execution, indent=2))
    else:
        print(f"Detection manifest: {'SUCCESS' if execution['success'] else 'FAILED'}")
        for step in execution["steps"]:
            print(
                f"  module: {step.get('module')} engine: {step.get('engine') or 'none'}"
                f" fallback: {step.get('fallback_used')}"
            )
            for attempt in step.get("attempts", []):
                print(
                    f"    - {attempt['engine']}: {attempt['status']}"
                    + (f" - {attempt.get('error') or attempt.get('skipped_reason')}" if attempt.get("error") or attempt.get("skipped_reason") else "")
                )
        for artifact in execution["artifacts"].values():
            print(f"  artifact: {artifact}")
        for error in execution["errors"]:
            print(f"  error: {error}")
    return 0 if execution["success"] else 1


async def run_detect_3d(args):
    """Detect in one image, then build a code-based 3D mesh from the detections."""
    from orchestrator.contract import build_detect_3d_manifest, execute_manifest
    from orchestrator.studio import StudioOrchestrator

    manifest = build_detect_3d_manifest(
        args.image,
        args.out,
        confidence=args.confidence,
        max_detections=args.max_detections,
        output_format=args.format,
        backend=args.backend,
    )
    workdir = Path(args.out)
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    orchestrator = StudioOrchestrator(code_backend=args.backend)
    execution = await execute_manifest(manifest, orchestrator.tool_registry, args.out)

    model_path = execution["artifacts"].get("model")
    mesh_info: Optional[Dict[str, Any]] = None
    mesh_ok = False
    if model_path:
        try:
            import trimesh

            loaded = trimesh.load(model_path)
            if isinstance(loaded, trimesh.Scene):
                mesh = loaded.to_geometry() if hasattr(loaded, "to_geometry") else loaded.dump(concatenate=True)
            else:
                mesh = loaded
            mesh_info = {
                "path": str(model_path),
                "vertices": len(mesh.vertices),
                "faces": len(mesh.faces),
                "bounds": mesh.bounds.tolist() if mesh.bounds is not None else None,
            }
            mesh_ok = bool(mesh_info.get("vertices") and mesh_info.get("faces"))
        except Exception as exc:
            mesh_info = {"path": str(model_path), "error": str(exc)}
            mesh_ok = False

    if args.json:
        payload = dict(execution)
        if mesh_info is not None:
            payload["mesh"] = mesh_info
        print(json.dumps(payload, indent=2))
    else:
        print(f"3D manifest: {'SUCCESS' if execution['success'] else 'FAILED'}")
        for step in execution["steps"]:
            print(f"  {step.get('id')}: {step.get('status')}")
            if step.get("id") == "model" and isinstance(step.get("params"), dict):
                print(f"    detections: {len(step['params'].get('detections', []))}")
            if step.get("error"):
                print(f"    error: {step['error']}")
        if execution["artifacts"].get("detect"):
            print(f"  detections: {execution['artifacts']['detect']}")
        if model_path:
            print(f"  model: {model_path}")
        if mesh_info:
            if mesh_ok:
                print(f"  mesh: {mesh_info.get('vertices', 0)} vertices, {mesh_info.get('faces', 0)} faces")
                if mesh_info.get("bounds"):
                    print(f"  bounds: {mesh_info['bounds']}")
            else:
                print(f"  mesh: invalid or empty: {mesh_info}")
        for artifact in execution["artifacts"].values():
            print(f"  artifact: {artifact}")
        for error in execution["errors"]:
            print(f"  error: {error}")
    return 0 if execution["success"] and mesh_ok else 1


async def run_evaluate_manifest(args):
    """Run an evaluation suite as a manifest gate."""
    from engines import default_registry
    from engines.modules.detection import build_detection_tool_registry
    from orchestrator.contract import build_evaluation_manifest, execute_manifest

    manifest = build_evaluation_manifest(
        args.suite,
        args.image,
        args.out,
        request=f"Evaluate {args.suite}",
    )
    execution = await execute_manifest(
        manifest,
        build_detection_tool_registry(),
        args.out,
        engine_registry=default_registry(),
    )
    if args.json:
        print(json.dumps(execution, indent=2))
    else:
        print(f"Evaluation manifest: {'SUCCESS' if execution['success'] else 'FAILED'}")
        for step in execution["steps"]:
            report = step.get("data") or {}
            print(
                f"  evaluate: {step.get('status')} — "
                f"{report.get('passed', 0)}/{report.get('total', 0)} passed"
            )
            if step.get("error"):
                print(f"    error: {step['error']}")
        for artifact in execution["artifacts"].values():
            print(f"  artifact: {artifact}")
        for error in execution["errors"]:
            print(f"  error: {error}")
    return 0 if execution["success"] else 1


async def run_engines(args):
    """Run a module through the engine registry and fallback chain."""
    from engines import default_registry, execute_module
    from engines.modules.detection import build_detection_tool_registry
    from orchestrator.tools import ToolRegistry

    registry = default_registry()
    tool_registry = build_detection_tool_registry()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.engine_command == "evaluate":
        from engines.evaluation import default_cases, load_cases, run_evaluation, write_evaluation_report

        cases = load_cases(args.suite, args.image) if args.suite else default_cases(args.image)
        report = await run_evaluation(cases, registry, tool_registry)
        write_evaluation_report(report, str(out / "evaluation.json"))
        if args.json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(f"Evaluation: {report.passed}/{report.total} passed")
            for result in report.results:
                print(
                    f"  [{'PASS' if result.passed else 'FAIL'}] {result.case_id}"
                    f": {result.engine or 'none'}"
                    + (" (fallback)" if result.fallback_used else "")
                )
                print(f"      {result.detail}")
            print(f"  artifact: {out / 'evaluation.json'}")
        return 0 if report.failed == 0 else 1

    if args.engine_command == "detect":
        result = await execute_module(
            "detection",
            {
                "image_path": args.image,
                "confidence": args.confidence,
                "max_detections": args.max_detections,
            },
            registry,
            tool_registry,
        )
        (out / "detections.json").write_text(
            json.dumps(result.data if result.data is not None else {}, indent=2),
            encoding="utf-8",
        )
        (out / "engine-execution.json").write_text(
            json.dumps(result.to_dict(), indent=2), encoding="utf-8"
        )
        if args.json:
            print(json.dumps(result.to_dict(), indent=2))
        else:
            status = "SUCCESS" if result.success else "FAILED"
            print(f"Detection engine: {status}")
            print(f"  chosen: {result.engine or 'none'}")
            if result.fallback_used:
                print(f"  fallback: {result.fallback_reason}")
            for attempt in result.attempts:
                print(
                    f"  - {attempt['engine']}: {attempt['status']}" 
                    f" ({attempt.get('duration_s', 0)}s)"
                    + (f" - {attempt.get('error') or attempt.get('skipped_reason')}" if attempt.get('error') or attempt.get('skipped_reason') else "")
                )
            for artifact in ("detections.json", "engine-execution.json"):
                print(f"  artifact: {out / artifact}")
            for error in ([result.error] if result.error else []):
                print(f"  error: {error}")
        return 0 if result.success else 1

    # reasoning plan
    detections = []
    if args.detections:
        payload = json.loads(Path(args.detections).read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            detections = payload.get("detections", [])
        elif isinstance(payload, list):
            detections = payload
        else:
            print("Error: --detections must contain a list or an object with detections")
            return 2
    result = await execute_module(
        "reasoning",
        {
            "request": args.request,
            "detections": detections,
            "task": args.task,
        },
        registry,
        ToolRegistry(),
    )
    (out / "plan.json").write_text(
        json.dumps(result.data if result.data is not None else {}, indent=2),
        encoding="utf-8",
    )
    (out / "engine-execution.json").write_text(
        json.dumps(result.to_dict(), indent=2), encoding="utf-8"
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        status = "SUCCESS" if result.success else "FAILED"
        print(f"Reasoning engine: {status}")
        print(f"  chosen: {result.engine or 'none'}")
        if result.fallback_used:
            print(f"  fallback: {result.fallback_reason}")
        if result.success:
            plan = result.data.get("plan", {})
            for index, step in enumerate(plan.get("steps", []), start=1):
                print(f"  {index}. {step.get('id')}: {step.get('description')}")
        for error in ([result.error] if result.error else []):
            print(f"  error: {error}")
    return 0 if result.success else 1


async def run_svg(args):
    """Run SVG generation only."""
    from svg_gen import generate_svg

    result = await generate_svg(args.prompt, style=args.style, width=args.width, height=args.height)

    if result["success"]:
        print(result["svg"])
    else:
        print(f"Error: {result['error']}")
        return 1

    return 0


async def run_to3d(args):
    """Run 2D→3D conversion only."""
    from to3d import convert_2d_to_3d

    result = await convert_2d_to_3d(args.input, output_format=args.format, num_views=args.views,
                                   backend=args.backend)

    if result["success"]:
        print(f"3D model saved to: {result['output_path']}")
    else:
        print(f"Error: {result['error']}")
        return 1

    return 0


async def run_memory(args):
    """Run memory query/store."""
    from memory import query_memory, store_memory

    if args.query:
        result = await query_memory(args.query, top_k=args.top_k)
        if result["success"]:
            print(f"Found {result['count']} memories:")
            for r in result["results"]:
                print(f"  - {r['content'][:100]}... (sim: {r['similarity']:.3f})")
        else:
            print(f"Error: {result['error']}")
            return 1
    elif args.store:
        result = await store_memory(args.store, metadata={"source": "cli"})
        if result["success"]:
            print(f"Stored memory: {result['entry_id']}")
        else:
            print(f"Error: {result['error']}")
            return 1

    return 0


async def run_audio(args):
    """Run audio tasks."""
    if args.tts:
        from audio import tts_speak
        result = await tts_speak(args.tts, voice=args.voice)
        if result["success"]:
            print(f"Audio saved to: {result['output_path']}")
        else:
            print(f"Error: {result['error']}")
            return 1

    elif args.asr:
        from audio import asr_transcribe
        result = await asr_transcribe(args.asr)
        if result["success"]:
            print(f"Transcription: {result['transcription']}")
        else:
            print(f"Error: {result['error']}")
            return 1

    elif args.understand:
        from audio import audio_understand
        result = await audio_understand(args.understand, args.question)
        if result["success"]:
            print(f"Answer: {result['answer']}")
        else:
            print(f"Error: {result['error']}")
            return 1

    return 0


async def run_chat(args):
    """Interactive chat with orchestrator."""
    from orchestrator import VisualOrchestrator

    config_path = Path(args.config) if args.config else None
    orchestrator = VisualOrchestrator(config_path)

    print("vis-obj-dctn-svg Chat (type 'exit' to quit)")
    print("Available tools:", [t["function"]["name"] for t in orchestrator.get_available_tools()])

    while True:
        try:
            user_input = input("\n> ").strip()
            if user_input.lower() in ("exit", "quit"):
                break

            if user_input:
                response = await orchestrator.chat(user_input)
                print(response)

        except KeyboardInterrupt:
            break
        except EOFError:
            break

    print("\nGoodbye!")
    return 0


def main():
    parser = argparse.ArgumentParser(description="vis-obj-dctn-svg: Visual Object Detection, SVG, 3D Pipeline")
    parser.add_argument("-c", "--config", help="Path to config YAML")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")

    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # Full pipeline
    pipeline_parser = subparsers.add_parser("pipeline", help="Run full pipeline")
    pipeline_parser.add_argument("image", help="Input image path")
    pipeline_parser.add_argument("--prompt", help="Additional prompt for SVG generation")
    pipeline_parser.add_argument("--no-3d", action="store_true", help="Disable 3D conversion")
    pipeline_parser.add_argument("--no-memory", action="store_true", help="Disable memory storage")

    # Detection only
    det_parser = subparsers.add_parser("detect", help="Run object detection")
    det_parser.add_argument("image", help="Input image path")
    det_parser.add_argument("--confidence", type=float, default=0.3, help="Confidence threshold")
    det_parser.add_argument("--max-det", type=int, default=10, help="Max detections")

    # Detection slice through the manifest/execution contract
    manifest_parser = subparsers.add_parser(
        "detect-manifest",
        help="Run the detection slice through the manifest/execution contract",
    )
    manifest_parser.add_argument("image", help="Input image path")
    manifest_parser.add_argument("--out", default="output", help="Workspace/output directory")
    manifest_parser.add_argument("--confidence", type=float, default=0.25, help="Confidence threshold")
    manifest_parser.add_argument("--max-det", dest="max_detections", type=int, default=10, help="Max detections")
    manifest_parser.add_argument("--json", action="store_true", help="Print the full execution as JSON")

    # Detection as a manifest module step with engine fallback
    engine_manifest_parser = subparsers.add_parser(
        "detect-engine-manifest",
        help="Run detection as a manifest module step with engine fallback",
    )
    engine_manifest_parser.add_argument("image", help="Input image path")
    engine_manifest_parser.add_argument("--out", default="output/engine-manifest", help="Workspace/output directory")
    engine_manifest_parser.add_argument("--confidence", type=float, default=0.25)
    engine_manifest_parser.add_argument("--max-det", dest="max_detections", type=int, default=10)
    engine_manifest_parser.add_argument("--json", action="store_true", help="Print the full execution as JSON")

    evaluate_manifest_parser = subparsers.add_parser(
        "evaluate-manifest",
        help="Run an evaluation suite as a manifest gate",
    )
    evaluate_manifest_parser.add_argument("--suite", default="evaluation_cases.example.json", help="Evaluation suite JSON")
    evaluate_manifest_parser.add_argument("--image", default="test.jpg", help="Default image for cases")
    evaluate_manifest_parser.add_argument("--out", default="output/evaluation-manifest", help="Workspace/output directory")
    evaluate_manifest_parser.add_argument("--json", action="store_true", help="Print the full execution as JSON")

    three_d_parser = subparsers.add_parser(
        "3d",
        help="Detect in one image, then build a code-based 3D mesh from the detections",
    )
    three_d_parser.add_argument("image", help="Input image path")
    three_d_parser.add_argument("--out", default="output/real-3d", help="Workspace/output directory")
    three_d_parser.add_argument("--format", choices=["stl", "glb"], default="glb", help="3D output format")
    three_d_parser.add_argument("--backend", choices=["auto", "openscad", "trimesh"], default="trimesh", help="3D code backend")
    three_d_parser.add_argument("--confidence", type=float, default=0.25, help="Detection confidence")
    three_d_parser.add_argument("--max-det", dest="max_detections", type=int, default=10, help="Max detections")
    three_d_parser.add_argument("--json", action="store_true", help="Print the full execution as JSON")

    # Engine/module execution: algorithms, modules, fallback
    engines_parser = subparsers.add_parser(
        "engines",
        help="Run a module through the engine registry and fallback chain",
    )
    engine_subparsers = engines_parser.add_subparsers(dest="engine_command", required=True)

    engine_detect = engine_subparsers.add_parser(
        "detect",
        help="Run detection through the engine/fallback chain",
    )
    engine_detect.add_argument("image", help="Input image path")
    engine_detect.add_argument("--out", default="output/engine", help="Output directory")
    engine_detect.add_argument("--confidence", type=float, default=0.25)
    engine_detect.add_argument("--max-det", dest="max_detections", type=int, default=10)
    engine_detect.add_argument("--json", action="store_true", help="Print the full engine result as JSON")

    engine_plan = engine_subparsers.add_parser(
        "plan",
        help="Run deterministic reasoning planning",
    )
    engine_plan.add_argument("--request", required=True, help="Build request")
    engine_plan.add_argument("--detections", help="Optional JSON file with a detections list")
    engine_plan.add_argument("--task", default="build", help="Plan task (default: build)")
    engine_plan.add_argument("--out", default="output/engine-plan", help="Output directory")
    engine_plan.add_argument("--json", action="store_true", help="Print the full engine result as JSON")

    engine_evaluate = engine_subparsers.add_parser(
        "evaluate",
        help="Run the engine/module evaluation suite",
    )
    engine_evaluate.add_argument("--image", default="test.jpg", help="Input image for detection cases")
    engine_evaluate.add_argument("--suite", default=None, help="Optional custom evaluation suite JSON")
    engine_evaluate.add_argument("--out", default="output/evaluation", help="Output directory")
    engine_evaluate.add_argument("--json", action="store_true", help="Print the full report as JSON")

    # SVG generation
    svg_parser = subparsers.add_parser("svg", help="Generate SVG")
    svg_parser.add_argument("prompt", help="Text prompt")
    svg_parser.add_argument("--style", choices=["auto", "metal", "unlimited"], default="auto")
    svg_parser.add_argument("--width", type=int, default=512)
    svg_parser.add_argument("--height", type=int, default=512)

    # 2D→3D
    to3d_parser = subparsers.add_parser("to3d", help="Convert 2D to 3D")
    to3d_parser.add_argument("input", help="Input image/SVG path")
    to3d_parser.add_argument("--format", choices=["glb", "obj", "ply"], default="glb")
    to3d_parser.add_argument("--views", type=int, default=4)
    to3d_parser.add_argument("--backend", choices=["auto", "scutta", "triposr", "triposplat"], default="auto",
                            help="3D backend: auto (scutta when available), scutta (code-based CSG), or tripo reconstruction")

    # Studio
    studio_parser = subparsers.add_parser("studio", help="Run the studio loop and write a manifest")
    studio_parser.add_argument("image", help="Input image path")
    studio_parser.add_argument("--prompt", default="", help="Additional prompt for SVG")
    studio_parser.add_argument("--no-3d", action="store_true", help="Disable 3D generation")
    studio_parser.add_argument("--no-memory", action="store_true", help="Disable memory storage")
    studio_parser.add_argument("--format", choices=["stl", "glb"], default="stl", help="3D output format")
    studio_parser.add_argument("--backend", choices=["auto", "openscad", "trimesh"], default="auto", help="3D code backend")
    studio_parser.add_argument("--output-dir", default="output", help="Workspace/output directory")
    studio_parser.add_argument("--local-model", action="store_true", help="Use the local phone model to choose the route")
    studio_parser.add_argument("--local-model-url", default="http://10.9.0.2:8080/v1/chat/completions", help="Local model endpoint")
    studio_parser.add_argument("--provider", choices=["local", "cloud", "none"], default=None, help="Planner provider; cloud can fall back to local")
    studio_parser.add_argument("--cloud-model-url", default=None, help="OpenAI-compatible chat completions endpoint for the cloud planner")
    studio_parser.add_argument("--session-id", default=None, help="Session id for resume/continue")
    studio_parser.add_argument("--resume", action="store_true", help="Resume an existing session")
    studio_parser.add_argument("--no-fallback-local", action="store_true", help="Do not fall back from cloud to local planner")
    studio_parser.add_argument("--json", action="store_true", help="Print the full manifest as JSON")

    # Memory
    mem_parser = subparsers.add_parser("memory", help="Query or store memory")
    mem_parser.add_argument("--query", help="Query text")
    mem_parser.add_argument("--store", help="Text to store")
    mem_parser.add_argument("--top-k", type=int, default=5)

    # Audio
    audio_parser = subparsers.add_parser("audio", help="Audio tasks")
    audio_parser.add_argument("--tts", help="Text to speak")
    audio_parser.add_argument("--asr", help="Audio file to transcribe")
    audio_parser.add_argument("--understand", help="Audio file to understand")
    audio_parser.add_argument("--question", help="Question for audio understanding")
    audio_parser.add_argument("--voice", default="default")

    # Chat
    chat_parser = subparsers.add_parser("chat", help="Interactive chat")

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if not args.command:
        parser.print_help()
        return 1

    # Run async command
    commands = {
        "pipeline": run_pipeline,
        "studio": run_studio,
        "detect": run_detection,
        "detect-manifest": run_studio_detect,
        "detect-engine-manifest": run_detect_engine_manifest,
        "evaluate-manifest": run_evaluate_manifest,
        "3d": run_detect_3d,
        "engines": run_engines,
        "svg": run_svg,
        "to3d": run_to3d,
        "memory": run_memory,
        "audio": run_audio,
        "chat": run_chat,
    }

    if args.command in commands:
        return asyncio.run(commands[args.command](args))
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())