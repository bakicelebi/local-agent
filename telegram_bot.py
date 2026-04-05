#!/usr/bin/env python3
"""Telegram bot frontend for local-agent, powered by llama.cpp.

Verbose mode: streams thinking, tool calls, approval prompts, and results
as individual Telegram messages so the user sees everything in real time.
"""

import argparse
import asyncio
import json
import logging
import os
import time

from openai import OpenAI
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    MessageHandler,
    filters,
)

from core import TOOLS, SYSTEM_PROMPT, execute_tool, format_tool_call, strip_thinking

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
log = logging.getLogger("telegram-agent")

# Per-user state
sessions: dict[int, list] = {}          # conversation messages
auto_approve: dict[int, set] = {}       # per-user auto-approved tools
pending_approvals: dict[str, asyncio.Future] = {}  # callback_id -> Future

ALLOWED_USERS: set[int] = set()
READ_ONLY_TOOLS = {"glob", "grep", "read", "web_fetch"}
MAX_HISTORY = 40
MAX_STEPS = 15

# Serialize LLM calls — llama-server has 1 slot
llm_lock = asyncio.Lock()
# Per-user lock to prevent a user sending multiple messages that interleave
user_locks: dict[int, asyncio.Lock] = {}


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_session(user_id: int) -> list:
    if user_id not in sessions:
        sessions[user_id] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if user_id not in auto_approve:
        auto_approve[user_id] = set(READ_ONLY_TOOLS)
    return sessions[user_id]


def trim_session(messages: list) -> list:
    if len(messages) <= MAX_HISTORY + 1:
        return messages
    return [messages[0]] + messages[-(MAX_HISTORY):]


async def send(chat, text: str, parse_mode=None):
    """Send text, splitting at Telegram's 4096 char limit."""
    for i in range(0, len(text), 4000):
        await chat.send_message(text[i : i + 4000], parse_mode=parse_mode)


def escape_md(text: str) -> str:
    """Escape special chars for Telegram MarkdownV2."""
    special = r"_*[]()~`>#+-=|{}.!\\"
    return "".join(f"\\{c}" if c in special else c for c in text)


# ── Commands ──────────────────────────────────────────────────────────────────

async def cmd_start(update: Update, context) -> None:
    user = update.effective_user
    if ALLOWED_USERS and user.id not in ALLOWED_USERS:
        await update.message.reply_text("Not authorized.")
        return
    sessions.pop(user.id, None)
    auto_approve.pop(user.id, None)
    await update.message.reply_text(
        "🤖 Local Agent (Gemma 4 E4B)\n\n"
        "I can run commands, read/write files, search code, and fetch URLs.\n"
        "You'll see my thinking and tool calls in real time.\n"
        "Write/bash/edit tools need your approval.\n\n"
        "/reset — clear conversation\n"
        "/yolo — auto-approve everything\n"
        "/status — session info"
    )


async def cmd_reset(update: Update, context) -> None:
    user = update.effective_user
    if ALLOWED_USERS and user.id not in ALLOWED_USERS:
        return
    sessions.pop(user.id, None)
    auto_approve.pop(user.id, None)
    await update.message.reply_text("🗑 Session cleared.")


async def cmd_yolo(update: Update, context) -> None:
    user = update.effective_user
    if ALLOWED_USERS and user.id not in ALLOWED_USERS:
        return
    auto_approve[user.id] = {"bash", "read", "write", "edit", "glob", "grep", "web_fetch"}
    await update.message.reply_text("⚡ YOLO mode: all tools auto-approved for this session.")


async def cmd_status(update: Update, context) -> None:
    user = update.effective_user
    if ALLOWED_USERS and user.id not in ALLOWED_USERS:
        return
    msgs = get_session(user.id)
    n = len(msgs) - 1
    approved = auto_approve.get(user.id, set())
    await update.message.reply_text(
        f"📊 Session status\n"
        f"Messages: {n}\n"
        f"Auto-approved: {', '.join(sorted(approved))}\n"
        f"Working dir: {os.getcwd()}\n"
        f"Active sessions: {len(sessions)}"
    )


# ── Approval via inline keyboard ─────────────────────────────────────────────

async def handle_callback(update: Update, context) -> None:
    query = update.callback_query
    await query.answer()

    data = query.data  # e.g. "approve:abc123" or "deny:abc123" or "always:abc123:bash"
    parts = data.split(":")
    action = parts[0]
    callback_id = parts[1]

    future = pending_approvals.get(callback_id)
    if not future or future.done():
        await query.edit_message_text(query.message.text + "\n\n(expired)")
        return

    if action == "approve":
        future.set_result("approve")
        await query.edit_message_text(query.message.text + "\n\n✅ Approved")
    elif action == "always":
        tool_name = parts[2] if len(parts) > 2 else ""
        future.set_result(f"always:{tool_name}")
        await query.edit_message_text(query.message.text + f"\n\n✅ Always approved ({tool_name})")
    else:
        future.set_result("deny")
        await query.edit_message_text(query.message.text + "\n\n❌ Denied")


async def request_approval(chat, user_id: int, tool_name: str, display: str, args: dict) -> bool:
    """Send an approval prompt and wait for the user to click a button."""
    callback_id = f"{user_id}_{time.time_ns()}"

    # Build the approval message with details
    lines = [f"🔐 Approve {tool_name}?\n"]
    lines.append(f"  {display}")

    if tool_name == "edit":
        old = args.get("old_string", "")[:200]
        new = args.get("new_string", "")[:200]
        lines.append(f"\n- {old}")
        lines.append(f"+ {new}")
    elif tool_name == "write":
        content = args.get("content", "")
        lines.append(f"\n({len(content)} bytes)")

    keyboard = InlineKeyboardMarkup([
        [
            InlineKeyboardButton("✅ Yes", callback_data=f"approve:{callback_id}"),
            InlineKeyboardButton("❌ No", callback_data=f"deny:{callback_id}"),
            InlineKeyboardButton(f"🔓 Always ({tool_name})", callback_data=f"always:{callback_id}:{tool_name}"),
        ]
    ])

    msg_text = "\n".join(lines)
    if len(msg_text) > 4000:
        msg_text = msg_text[:4000] + "..."

    await chat.send_message(msg_text, reply_markup=keyboard)

    # Wait for callback (timeout after 120s)
    future = asyncio.get_event_loop().create_future()
    pending_approvals[callback_id] = future

    try:
        result = await asyncio.wait_for(future, timeout=120)
    except asyncio.TimeoutError:
        pending_approvals.pop(callback_id, None)
        await chat.send_message("⏰ Approval timed out — denied.")
        return False
    finally:
        pending_approvals.pop(callback_id, None)

    if result.startswith("always:"):
        tool = result.split(":", 1)[1]
        if user_id not in auto_approve:
            auto_approve[user_id] = set(READ_ONLY_TOOLS)
        auto_approve[user_id].add(tool)
        return True
    return result == "approve"


# ── Main message handler (verbose agent loop) ────────────────────────────────

async def handle_message(update: Update, context) -> None:
    user = update.effective_user
    if ALLOWED_USERS and user.id not in ALLOWED_USERS:
        log.warning(f"Unauthorized user {user.id} ({user.username})")
        return

    text = update.message.text
    if not text:
        return

    log.info(f"[{user.id}] {text[:100]}")
    chat = update.message.chat

    # Per-user lock: prevent interleaving if same user sends multiple messages
    if user.id not in user_locks:
        user_locks[user.id] = asyncio.Lock()

    if user_locks[user.id].locked():
        await chat.send_message("⏳ Still working on your previous request...")
        return

    async with user_locks[user.id]:
        messages = get_session(user.id)
        messages.append({"role": "user", "content": text})
        sessions[user.id] = trim_session(messages)
        messages = sessions[user.id]

        client: OpenAI = context.bot_data["client"]
        thinking_enabled: bool = context.bot_data["thinking"]
        user_approved = auto_approve.get(user.id, set(READ_ONLY_TOOLS))

        extra_body = {}
        if thinking_enabled:
            extra_body["enable_thinking"] = True

        for step in range(1, MAX_STEPS + 1):
            await chat.send_action("typing")

            # ── Call the model (serialized across all users) ──────────────
            t0 = time.time()
            try:
                async with llm_lock:
                    kwargs = dict(model="local", messages=messages, tools=TOOLS, temperature=1.0, top_p=0.95)
                    if extra_body:
                        kwargs["extra_body"] = extra_body
                    # Run sync OpenAI call in thread to not block event loop
                    loop = asyncio.get_event_loop()
                    response = await loop.run_in_executor(
                        None, lambda: client.chat.completions.create(**kwargs)
                    )
            except Exception as e:
                log.exception(f"LLM error for {user.id}")
                await chat.send_message(f"❌ LLM error: {e}")
                return

            elapsed = time.time() - t0
            choice = response.choices[0]
            msg = choice.message
            usage = response.usage
            content = msg.content or ""

            # ── Token stats ───────────────────────────────────────────────
            if usage:
                tps = usage.completion_tokens / elapsed if elapsed > 0 else 0
                stats = f"⚡ step {step} | {elapsed:.1f}s | {tps:.0f} tk/s | prompt={usage.prompt_tokens} gen={usage.completion_tokens}"
                await chat.send_message(stats)

            # ── Thinking ──────────────────────────────────────────────────
            thinking_text, visible = strip_thinking(content)
            if thinking_text:
                if len(thinking_text) > 2000:
                    thinking_text = thinking_text[:2000] + "..."
                await chat.send_message(f"💭 Thinking:\n\n{thinking_text}")

            # ── Build assistant message for history ───────────────────────
            assistant_msg = {"role": "assistant", "content": content}
            if msg.tool_calls:
                assistant_msg["tool_calls"] = [
                    {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                    for tc in msg.tool_calls
                ]
            messages.append(assistant_msg)

            # ── No tool calls → final response ───────────────────────────
            if not msg.tool_calls:
                if visible and visible.strip():
                    await send(chat, visible)
                else:
                    await chat.send_message("(done, no text response)")
                return

            # ── If model also said something alongside tool calls ─────────
            if visible and visible.strip():
                await chat.send_message(f"💬 {visible}")

            # ── Execute tool calls ────────────────────────────────────────
            for tc in msg.tool_calls:
                fn_name = tc.function.name
                fn_args = json.loads(tc.function.arguments)
                display = format_tool_call(fn_name, fn_args)

                needs_approval = fn_name not in user_approved

                if needs_approval:
                    approved = await request_approval(chat, user.id, fn_name, display, fn_args)
                    if not approved:
                        await chat.send_message(f"🚫 Denied: {fn_name}")
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": "Tool call denied by user. Do not retry this exact call.",
                        })
                        continue
                else:
                    await chat.send_message(f"🔧 {fn_name}: {display}")

                await chat.send_action("typing")
                # Run tool in thread to not block event loop
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(None, lambda n=fn_name, a=fn_args: execute_tool(n, a))
                if len(result) > 12000:
                    result = result[:12000] + "\n... (truncated)"

                preview = result[:1500]
                if len(result) > 1500:
                    preview += f"\n... ({len(result)} chars total)"
                await chat.send_message(f"📋 Result ({len(result)} chars):\n\n{preview}")

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })

        # Max steps reached
        await chat.send_message(f"⚠️ Reached max steps ({MAX_STEPS}). Stopping.")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Telegram bot for local-agent")
    parser.add_argument("--token", required=True, help="Telegram bot token")
    parser.add_argument("--allow", type=str, default="", help="Comma-separated allowed user IDs (empty = allow all)")
    parser.add_argument("--port", type=int, default=8080, help="llama-server port (default: 8080)")
    parser.add_argument("--thinking", action="store_true", help="Enable model thinking mode")
    args = parser.parse_args()

    global ALLOWED_USERS
    if args.allow:
        ALLOWED_USERS = {int(uid.strip()) for uid in args.allow.split(",")}
        log.info(f"Allowed users: {ALLOWED_USERS}")
    else:
        log.warning("No user allowlist set — anyone can use this bot!")

    client = OpenAI(base_url=f"http://localhost:{args.port}/v1", api_key="local")

    try:
        client.models.list()
        log.info(f"Connected to llama-server on port {args.port}")
    except Exception as e:
        log.error(f"Cannot reach llama-server on port {args.port}: {e}")
        return

    app = Application.builder().token(args.token).concurrent_updates(True).build()
    app.bot_data["client"] = client
    app.bot_data["thinking"] = args.thinking

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("reset", cmd_reset))
    app.add_handler(CommandHandler("yolo", cmd_yolo))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CallbackQueryHandler(handle_callback))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    log.info("Bot starting...")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
