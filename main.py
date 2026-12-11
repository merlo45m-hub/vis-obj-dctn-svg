#!/usr/bin/env python3
"""
vis-obj-dctn-svg - Visual Object Detection, SVG Generation, 2D→3D Conversion
Main entry point for the pipeline.
"""

import argparse
import asyncio
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from orchestrator import VisualOrchestrator
from config import load_config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


async def run_pipeline(args):
    """Run the full detection → SVG → 3D pipeline."""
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


async def run_detection(args):
    """Run object detection only."""
    from detection import detect_objects
    from config import load_config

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
        "detect": run_detection,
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