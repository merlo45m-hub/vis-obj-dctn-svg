#!/usr/bin/env python3
"""
MagicDesk MCP Client for vis-obj-dctn-svg pipeline automation.
Runs the pipeline headlessly via MagicDesk's MCP server.
Requires MagicDesk MCP server enabled (Settings → Integrations → MCP).
"""

import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

try:
    from mcp.client.session import ClientSession
    from mcp.client.stdio import stdio_client
    from mcp.types import CallToolRequest, ListToolsRequest
except ImportError:
    print("Install MCP: pip install mcp")
    sys.exit(1)


class MagicDeskMCPClient:
    """Client for MagicDesk MCP server."""

    def __init__(self, mcp_command: str = "magicdesk", mcp_args: list = None):
        self.mcp_command = mcp_command
        self.mcp_args = mcp_args or ["mcp", "stdio"]
        self.session: Optional[ClientSession] = None
        self._stdio = None

    async def connect(self):
        """Connect to MagicDesk MCP server via stdio."""
        self._stdio = await stdio_client(self.mcp_command, self.mcp_args).__aenter__()
        read, write = self._stdio
        self.session = ClientSession(read, write)
        await self.session.__aenter__()
        await self.session.initialize()
        print("Connected to MagicDesk MCP server")

    async def disconnect(self):
        """Disconnect from MCP server."""
        if self.session:
            await self.session.__aexit__(None, None, None)
        if self._stdio:
            await self._stdio.__aexit__(None, None, None)

    async def list_tools(self) -> list:
        """List available MCP tools."""
        result = await self.session.send_request(ListToolsRequest())
        return result.tools

    async def run_terminal(self, command: str, cwd: str = None, session_type: str = "User") -> Dict[str, Any]:
        """Run command in MagicDesk terminal (User/Shell/Termux)."""
        return await self.session.call_tool("run_terminal", {
            "command": command,
            "cwd": cwd or "/mnt/android/claude-projects/vis-obj-dctn-svg",
            "session_type": session_type,
        })

    async def run_shroot(self, command: str, env_name: str = "vis-obj-dctn-svg") -> Dict[str, Any]:
        """Run command in Shroot environment."""
        return await self.session.call_tool("run_shroot", {
            "command": command,
            "environment": env_name,
            "session_type": "User",
        })

    async def get_file(self, path: str) -> Dict[str, Any]:
        """Read file from Android filesystem."""
        return await self.session.call_tool("read_file", {"path": path})

    async def write_file(self, path: str, content: str) -> Dict[str, Any]:
        """Write file to Android filesystem."""
        return await self.session.call_tool("write_file", {"path": path, "content": content})

    async def list_directory(self, path: str) -> Dict[str, Any]:
        """List directory contents."""
        return await self.session.call_tool("list_directory", {"path": path})

    async def start_desktop(self, display_id: int = 0) -> Dict[str, Any]:
        """Start MagicDesk Desktop on display."""
        return await self.session.call_tool("start_desktop", {"display_id": display_id})

    async def stop_desktop(self) -> Dict[str, Any]:
        """Stop MagicDesk Desktop."""
        return await self.session.call_tool("stop_desktop", {})


async def run_pipeline_via_mcp(
    image_path: str,
    prompt: str = "",
    enable_3d: bool = False,
    enable_memory: bool = True,
    use_shroot: bool = True,
) -> Dict[str, Any]:
    """
    Run the full vis-obj-dctn-svg pipeline via MagicDesk MCP.

    Args:
        image_path: Path to input image (on Android filesystem)
        prompt: Additional prompt for SVG generation
        enable_3d: Run 2D→3D conversion (requires Shroot + TripoSR)
        enable_memory: Store results in vector memory (requires Shroot + chromadb)
        use_shroot: Use Shroot for heavy components (TripoSR, chromadb, audio)
    """
    client = MagicDeskMCPClient()
    await client.connect()

    try:
        # Verify tools available
        tools = await client.list_tools()
        tool_names = [t.name for t in tools]
        print(f"Available MCP tools: {tool_names}")

        project_dir = "/mnt/android/claude-projects/vis-obj-dctn-svg"
        results = {}

        # Step 1: Object Detection (Termux - lightweight)
        print("Step 1: Object Detection (Termux)...")
        det_cmd = f"cd {project_dir} && KMP_DUPLICATE_LIB_OK=TRUE python main.py detect {image_path} --confidence 0.25 --max-det 10"
        det_result = await client.run_terminal(det_cmd, session_type="User")
        results["detection"] = det_result
        print(f"Detection result: {det_result}")

        # Step 2: SVG Generation (Termux - llama.cpp)
        print("Step 2: SVG Generation (Termux)...")
        svg_prompt = prompt or "Generate SVG from detected objects"
        svg_cmd = f"cd {project_dir} && KMP_DUPLICATE_LIB_OK=TRUE python main.py svg \"{svg_prompt}\" --style auto"
        svg_result = await client.run_terminal(svg_cmd, session_type="User")
        results["svg_generation"] = svg_result

        # Extract SVG content
        svg_content = ""
        if svg_result.get("success") and "output" in svg_result:
            svg_content = svg_result["output"]
        results["svg"] = svg_content

        if not svg_content:
            raise RuntimeError("SVG generation returned empty content")

        # Step 3: Optional 2D→3D (Shroot - TripoSR)
        if enable_3d and use_shroot:
            print("Step 3: 2D→3D Conversion (Shroot)...")
            # Save SVG to file first
            svg_path = f"/tmp/pipeline_{hash(image_path)}.svg"
            await client.write_file(svg_path, svg_content)

            to3d_cmd = f"source /opt/venv/vis-obj-dctn-svg/bin/activate && cd {project_dir} && python -c \"\nimport asyncio\nfrom to3d import convert_2d_to_3d\nresult = asyncio.run(convert_2d_to_3d('{svg_path}', output_format='glb', num_views=4))\nprint(result)\n\""
            to3d_result = await client.run_shroot(to3d_cmd)
            results["to3d"] = to3d_result

        # Step 4: Optional Memory Storage (Shroot - chromadb)
        if enable_memory and use_shroot:
            print("Step 4: Memory Storage (Shroot)...")
            memory_cmd = f"source /opt/venv/vis-obj-dctn-svg/bin/activate && cd {project_dir} && python -c \"\nimport asyncio\nfrom memory import store_memory\nresult = asyncio.run(store_memory('Pipeline run: {prompt}. Image: {image_path}', metadata={{'image': '{image_path}', 'prompt': '{prompt}'}}))\nprint(result)\n\""
            mem_result = await client.run_shroot(memory_cmd)
            results["memory"] = mem_result

        return {"success": True, "results": results}

    except Exception as e:
        return {"success": False, "error": str(e)}

    finally:
        await client.disconnect()


async def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run vis-obj-dctn-svg pipeline via MagicDesk MCP")
    parser.add_argument("image", help="Input image path (Android filesystem)")
    parser.add_argument("--prompt", default="", help="Additional prompt for SVG")
    parser.add_argument("--3d", action="store_true", dest="enable_3d", help="Enable 2D→3D conversion")
    parser.add_argument("--memory", action="store_true", default=True, help="Enable memory storage")
    parser.add_argument("--termux-only", action="store_true", help="Run everything in Termux (no Shroot)")

    args = parser.parse_args()

    result = await run_pipeline_via_mcp(
        image_path=args.image,
        prompt=args.prompt,
        enable_3d=args.enable_3d,
        enable_memory=args.memory,
        use_shroot=not args.termux_only,
    )

    print(json.dumps(result, indent=2))
    sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    asyncio.run(main())