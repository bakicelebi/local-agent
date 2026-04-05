#!/usr/bin/env python3
"""Interactive CLI agent using llama-server's OpenAI-compatible API."""

import argparse
import json
import re
import pathlib
import time

from openai import OpenAI
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.syntax import Syntax

from core import TOOLS, SYSTEM_PROMPT, execute_tool, format_tool_call, strip_thinking

console = Console()

# Session-wide token counters
session_tokens = {"prompt": 0, "completion": 0, "total": 0}

# ── Permission model ─────────────────────────────────────────────────────────
AUTO_APPROVE = {"glob", "grep", "read", "web_fetch"}


def ask_approval(tool_name: str, display: str, args: dict) -> bool:
    console.print()
    console.print(Panel(display, title=f"[bold yellow]{tool_name}[/]", border_style="yellow", expand=False))

    if tool_name == "write":
        content = args.get("content", "")
        if content:
            lang = _guess_lang(args.get("path", ""))
            console.print(Syntax(content, lang, line_numbers=True, word_wrap=True))
    elif tool_name == "edit":
        old = args.get("old_string", "")
        new = args.get("new_string", "")
        console.print("[red]- " + old.replace("\n", "\n- ") + "[/red]")
        console.print("[green]+ " + new.replace("\n", "\n+ ") + "[/green]")

    try:
        choice = console.input("[bold yellow]approve? [/][dim](y)es / (n)o / (a)lways[/dim] ").strip().lower()
    except (KeyboardInterrupt, EOFError):
        return False

    if choice in ("a", "always"):
        AUTO_APPROVE.add(tool_name)
        console.print(f"  [dim]{tool_name} auto-approved for this session[/dim]")
        return True
    return choice in ("y", "yes", "")


def _guess_lang(path: str) -> str:
    ext_map = {
        ".py": "python", ".swift": "swift", ".ts": "typescript", ".tsx": "typescript",
        ".js": "javascript", ".jsx": "javascript", ".json": "json", ".yaml": "yaml",
        ".yml": "yaml", ".sh": "bash", ".zsh": "bash", ".md": "markdown",
        ".html": "html", ".css": "css", ".dart": "dart", ".go": "go", ".rs": "rust",
    }
    return ext_map.get(pathlib.Path(path).suffix.lower(), "text")


def chat(client: OpenAI, yolo: bool = False, thinking: bool = False):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    mode_flags = []
    if thinking:
        mode_flags.append("thinking")
    if yolo:
        mode_flags.append("yolo")
    mode_str = f" | {', '.join(mode_flags)}" if mode_flags else ""

    console.print(Panel.fit(
        f"[bold green]Local Agent[/]\n"
        f"[dim]llama.cpp + Gemma 4 E4B | Tools: bash, read, write, edit, glob, grep, web_fetch{mode_str}[/]",
        border_style="green",
    ))
    if not yolo:
        console.print("[dim]read-only tools auto-approved | write/bash require approval (y/n/a) | --yolo to skip[/dim]")
    console.print()

    extra_body = {}
    if thinking:
        extra_body["enable_thinking"] = True

    while True:
        try:
            user_input = console.input("[bold blue]> [/]")
        except (KeyboardInterrupt, EOFError):
            console.print()
            console.print(Panel(
                f"prompt: {session_tokens['prompt']}  |  "
                f"completion: {session_tokens['completion']}  |  "
                f"total: {session_tokens['total']}",
                title="[bold]session totals[/]",
                border_style="dim",
                expand=False,
            ))
            console.print("[dim]Goodbye.[/dim]")
            break

        if not user_input.strip():
            continue

        messages.append({"role": "user", "content": user_input})

        step = 0
        while True:
            step += 1
            t0 = time.time()
            try:
                kwargs = dict(model="local", messages=messages, tools=TOOLS, temperature=1.0, top_p=0.95)
                if extra_body:
                    kwargs["extra_body"] = extra_body
                response = client.chat.completions.create(**kwargs)
            except Exception as e:
                console.print(f"[red]API error: {e}[/red]")
                break

            choice = response.choices[0]
            msg = choice.message
            usage = response.usage
            elapsed = time.time() - t0

            if usage:
                session_tokens["prompt"] += usage.prompt_tokens
                session_tokens["completion"] += usage.completion_tokens
                session_tokens["total"] += usage.total_tokens
                tps = usage.completion_tokens / elapsed if elapsed > 0 else 0
                tk_line = (
                    f"[dim]step {step} | {elapsed:.1f}s | {tps:.1f} tk/s | "
                    f"prompt={usage.prompt_tokens} completion={usage.completion_tokens} "
                    f"| session: {session_tokens['total']}"
                )
                if hasattr(usage, "prompt_tokens_details") and usage.prompt_tokens_details:
                    cached = getattr(usage.prompt_tokens_details, "cached_tokens", 0)
                    if cached:
                        tk_line += f" cached={cached}"
                tk_line += "[/dim]"
                console.print(tk_line)

            content = msg.content or ""
            thinking_text, visible = strip_thinking(content)

            if thinking_text:
                console.print(Panel(thinking_text, title="[bold magenta]thinking[/]", border_style="magenta", expand=False))

            assistant_msg = {"role": "assistant", "content": content}
            if msg.tool_calls:
                assistant_msg["tool_calls"] = [
                    {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                    for tc in msg.tool_calls
                ]
            messages.append(assistant_msg)

            if visible and visible.strip():
                console.print()
                console.print(Markdown(visible))

            if not msg.tool_calls:
                if visible:
                    console.print()
                break

            for tc in msg.tool_calls:
                fn_name = tc.function.name
                fn_args = json.loads(tc.function.arguments)
                display = format_tool_call(fn_name, fn_args)
                needs_approval = not yolo and fn_name not in AUTO_APPROVE

                if needs_approval:
                    approved = ask_approval(fn_name, display, fn_args)
                    if not approved:
                        console.print(f"  [red]denied[/] [dim]{fn_name}[/dim]")
                        messages.append({"role": "tool", "tool_call_id": tc.id, "content": "Tool call denied by user. Do not retry this exact call."})
                        continue
                else:
                    console.print(f"  [yellow]{fn_name}[/] [dim]{display}[/dim]")

                result = execute_tool(fn_name, fn_args)
                if len(result) > 12000:
                    result = result[:12000] + "\n... (truncated)"
                console.print(f"  [dim]  -> {len(result)} chars[/dim]")
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local AI agent powered by llama.cpp")
    parser.add_argument("--yolo", action="store_true", help="Auto-approve all tool calls")
    parser.add_argument("--thinking", action="store_true", help="Enable thinking mode")
    parser.add_argument("--port", type=int, default=8080, help="llama-server port (default: 8080)")
    args = parser.parse_args()

    client = OpenAI(base_url=f"http://localhost:{args.port}/v1", api_key="local")
    chat(client, yolo=args.yolo, thinking=args.thinking)
