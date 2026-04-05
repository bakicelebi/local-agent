"""Shared tools, execution, and LLM agent loop for local-agent."""

import json
import os
import pathlib
import re
import subprocess
import urllib.request

from openai import OpenAI

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a shell command and return stdout/stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The shell command to execute"},
                    "timeout": {"type": "integer", "description": "Timeout in seconds (default: 120)"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read file contents with line numbers. Use offset/limit for large files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file"},
                    "offset": {"type": "integer", "description": "Start line (0-based, default: 0)"},
                    "limit": {"type": "integer", "description": "Max lines (default: 2000)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Create or overwrite a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file"},
                    "content": {"type": "string", "description": "Content to write"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Replace an exact string in a file. old_string must be unique (or use replace_all). Read the file first.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file"},
                    "old_string": {"type": "string", "description": "Exact text to find"},
                    "new_string": {"type": "string", "description": "Replacement text"},
                    "replace_all": {"type": "boolean", "description": "Replace all occurrences (default: false)"},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "glob",
            "description": "Find files by glob pattern (e.g. '**/*.swift').",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob pattern"},
                    "path": {"type": "string", "description": "Directory (default: cwd)"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Search file contents for a regex pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex pattern"},
                    "path": {"type": "string", "description": "Directory or file (default: cwd)"},
                    "include": {"type": "string", "description": "File glob filter (e.g. '*.swift')"},
                    "context": {"type": "integer", "description": "Context lines (default: 0)"},
                    "files_only": {"type": "boolean", "description": "Only return file paths (default: false)"},
                    "ignore_case": {"type": "boolean", "description": "Case insensitive (default: false)"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": "Fetch a URL and return text content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "The URL to fetch"},
                },
                "required": ["url"],
            },
        },
    },
]

SYSTEM_PROMPT = f"""You are a helpful local AI assistant with tools. Be concise and direct.

Working directory: {os.getcwd()}

Tools: bash (shell commands), read/write/edit (files), glob/grep (search), web_fetch (URLs).
Read files before editing. Use edit for changes, write for new files."""


def execute_tool(name: str, args: dict) -> str:
    try:
        if name == "bash":
            timeout = args.get("timeout", 120)
            result = subprocess.run(
                args["command"], shell=True, capture_output=True, text=True,
                timeout=timeout, cwd=os.getcwd(),
            )
            output = result.stdout
            if result.stderr:
                output += f"\n[stderr]\n{result.stderr}"
            if result.returncode != 0:
                output += f"\n[exit code: {result.returncode}]"
            return output or "(no output)"

        elif name == "read":
            path = os.path.expanduser(args["path"])
            offset = args.get("offset", 0)
            limit = args.get("limit", 2000)
            with open(path, "r") as f:
                lines = f.readlines()
            selected = lines[offset : offset + limit]
            numbered = [f"{i + offset + 1}\t{line}" for i, line in enumerate(selected)]
            result = "".join(numbered)
            if offset + limit < len(lines):
                result += f"\n... ({len(lines) - offset - limit} more lines)"
            return result

        elif name == "write":
            path = os.path.expanduser(args["path"])
            os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
            with open(path, "w") as f:
                f.write(args["content"])
            return f"Written to {path} ({len(args['content'])} bytes)"

        elif name == "edit":
            path = os.path.expanduser(args["path"])
            with open(path, "r") as f:
                content = f.read()
            old = args["old_string"]
            new = args["new_string"]
            replace_all = args.get("replace_all", False)
            if old == new:
                return "Error: old_string and new_string are identical"
            count = content.count(old)
            if count == 0:
                return f"Error: old_string not found in {path}"
            if count > 1 and not replace_all:
                return f"Error: old_string appears {count} times. Use replace_all=true or be more specific."
            new_content = content.replace(old, new) if replace_all else content.replace(old, new, 1)
            with open(path, "w") as f:
                f.write(new_content)
            replaced = count if replace_all else 1
            return f"Edited {path} ({replaced} replacement{'s' if replaced > 1 else ''})"

        elif name == "glob":
            search_path = pathlib.Path(args.get("path", ".")).expanduser()
            pattern = args["pattern"]
            matches = sorted(search_path.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
            if not matches:
                return "(no matches)"
            return "\n".join(str(m) for m in matches[:100])

        elif name == "grep":
            has_rg = subprocess.run("which rg", shell=True, capture_output=True).returncode == 0
            if has_rg:
                parts = ["rg", "--no-heading", "-n"]
                if args.get("ignore_case"):
                    parts.append("-i")
                if args.get("files_only"):
                    parts.append("-l")
                if args.get("context"):
                    parts.extend(["-C", str(args["context"])])
                if args.get("include"):
                    parts.extend(["--glob", args["include"]])
                parts.append(args["pattern"])
                parts.append(args.get("path", "."))
            else:
                parts = ["grep", "-rn"]
                if args.get("ignore_case"):
                    parts.append("-i")
                if args.get("files_only"):
                    parts.append("-l")
                if args.get("context"):
                    parts.extend(["-C", str(args["context"])])
                if args.get("include"):
                    parts.extend(["--include", args["include"]])
                parts.append(args["pattern"])
                parts.append(args.get("path", "."))
            result = subprocess.run(parts, capture_output=True, text=True, timeout=30)
            output = result.stdout
            lines = output.split("\n")
            if len(lines) > 200:
                output = "\n".join(lines[:200]) + f"\n... ({len(lines) - 200} more lines)"
            return output or "(no matches)"

        elif name == "web_fetch":
            url = args["url"]
            req = urllib.request.Request(url, headers={"User-Agent": "LocalAgent/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                content = resp.read().decode("utf-8", errors="replace")
            content = re.sub(r"<script[^>]*>.*?</script>", "", content, flags=re.DOTALL)
            content = re.sub(r"<style[^>]*>.*?</style>", "", content, flags=re.DOTALL)
            content = re.sub(r"<[^>]+>", " ", content)
            content = re.sub(r"\s+", " ", content).strip()
            return content[:15000] if len(content) > 15000 else content

        return f"Unknown tool: {name}"
    except Exception as e:
        return f"Error: {e}"


def format_tool_call(name: str, args: dict) -> str:
    if name == "bash":
        return f"$ {args.get('command', '')}"
    elif name == "read":
        return args.get("path", "")
    elif name == "write":
        return f"{args.get('path', '')} ({len(args.get('content', ''))} bytes)"
    elif name == "edit":
        return args.get("path", "")
    elif name == "glob":
        return f"{args.get('pattern', '')} in {args.get('path', '.')}"
    elif name == "grep":
        return f"'{args.get('pattern', '')}' in {args.get('path', '.')}"
    elif name == "web_fetch":
        return args.get("url", "")
    return f"{name}({json.dumps(args)})"


def strip_thinking(content: str) -> tuple[str, str]:
    """Extract thinking from content. Returns (thinking, visible)."""
    thinking_parts = []
    pattern = r"<\|channel>(.*?)<channel\|>"
    for m in re.finditer(pattern, content, re.DOTALL):
        thinking_parts.append(m.group(1).strip())
    if thinking_parts:
        thinking = "\n".join(thinking_parts)
        visible = re.sub(pattern, "", content, flags=re.DOTALL).strip()
        return thinking, visible
    return "", content


def run_agent_turn(client: OpenAI, messages: list, thinking: bool = False, max_steps: int = 15) -> str:
    """Run an agentic loop until the model produces a final text response.

    All tool calls are auto-approved (no interactive approval in Telegram).
    Returns the final visible text response.
    """
    extra_body = {}
    if thinking:
        extra_body["enable_thinking"] = True

    all_tool_logs = []
    final_text = ""

    for step in range(max_steps):
        kwargs = dict(
            model="local",
            messages=messages,
            tools=TOOLS,
            temperature=1.0,
            top_p=0.95,
        )
        if extra_body:
            kwargs["extra_body"] = extra_body

        response = client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        msg = choice.message
        content = msg.content or ""

        _thinking, visible = strip_thinking(content)

        # Build assistant message for history
        assistant_msg = {"role": "assistant", "content": content}
        if msg.tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ]
        messages.append(assistant_msg)

        if not msg.tool_calls:
            final_text = visible
            break

        # Execute tool calls
        for tc in msg.tool_calls:
            fn_name = tc.function.name
            fn_args = json.loads(tc.function.arguments)
            display = format_tool_call(fn_name, fn_args)
            all_tool_logs.append(f"🔧 {fn_name}: {display}")

            result = execute_tool(fn_name, fn_args)
            if len(result) > 12000:
                result = result[:12000] + "\n... (truncated)"

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            })
    else:
        final_text = "(max steps reached)"

    # Prepend tool log summary if tools were used
    if all_tool_logs:
        tool_summary = "\n".join(all_tool_logs)
        return f"{tool_summary}\n\n{final_text}" if final_text else tool_summary

    return final_text
