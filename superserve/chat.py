"""Standalone interactive agent for SuperServe, no pi required.

A coding-assistant REPL that talks to the local Ollama server and can actually
run tools (bash, read, write, ls) and roam the filesystem, just like pi. It
exposes that tool set to the model, executes tool calls locally, feeds the
results back, and streams the final answer.
"""

import json
import subprocess
import sys
import urllib.request

from . import tools

DEFAULT_HOST = "http://127.0.0.1:11434"
MAX_AGENT_TURNS = 12  # safety cap on number of consecutive tool-call loops

# ANSI colors (only used when stdout is a TTY).
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
BOLD = "\033[1m"
RESET = "\033[0m"

DEFAULT_SYSTEM = (
    "You are SuperServe, a helpful local AI coding assistant running entirely on "
    "this computer. You have tools to run shell commands and read/write files. "
    "Use them when the user asks you to inspect or modify code, files, or the "
    "system. For ordinary questions, answer directly in text. After using a tool, "
    "briefly summarize what you did. Keep responses concise."
)


def build_system(home=None, cwd=None):
    """Build the system prompt with the real home and working directory so the
    model stops guessing paths like /home/user. Pass explicit values in tests."""
    import os as _os
    home = home if home is not None else _os.path.expanduser("~")
    cwd = cwd if cwd is not None else _os.getcwd()
    return (
        "You are SuperServe, a helpful local AI coding assistant running entirely on "
        "this computer. You have tools to run shell commands and read/write files. "
        f"The user's home directory is \"{home}\" and the current working directory "
        f"is \"{cwd}\". When a path does not start with / or ~, assume it is relative "
        "to the working directory; if the user names a directory like 'Documents' "
        f"without a path, it usually means \"{home}/Documents\". "
        "Use tools when the user asks you to inspect or modify code, files, or the "
        "system. For ordinary questions, answer directly in text. After using a tool, "
        "briefly summarize what you did. Keep responses concise."
    )

# Reuse the proxy's detection of inline JSON tool calls, which Ollama sometimes
# emits in `content` instead of the structured `tool_calls` field.
from .proxy import looks_like_tool_call, parse_tool_call  # noqa: E402


def _c(*codes):
    """Return ANSI codes if stdout is a TTY, else empty strings."""
    if not sys.stdout.isatty():
        return ("", "")
    return ("".join(codes), RESET)


def _make_request(model, messages, tools_enabled):
    """Build the request payload sent to Ollama's OpenAI-compatible API."""
    payload = {"model": model, "messages": messages, "stream": False}
    if tools_enabled:
        payload["tools"] = tools.get_tool_definitions()
    return payload


def _post(url, payload):
    """POST JSON, return parsed JSON or raise RuntimeError."""
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read().decode()).get("error", {}).get("message", str(e))
        except Exception:
            msg = str(e)
        raise RuntimeError(f"API error {e.code}: {msg}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Could not reach {DEFAULT_HOST} ({e.reason}). Run `superserve up`.") from e


def _extract_tool_calls(response):
    """Return a list of (function_name, args_dict, call_id) from a response.

    Handles the structured `message.tool_calls` array plus Ollama's inline JSON
    tool calls in `content` (including several concatenated together)."""
    try:
        choice = response["choices"][0]
        message = choice.get("message") or {}
    except (KeyError, IndexError):
        return []

    result = []

    # Structured form.
    for tc in message.get("tool_calls") or []:
        fn = (tc.get("function") or {}).get("name")
        if not fn:
            continue
        args = (tc.get("function") or {}).get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {"_raw": args}
        id_ = tc.get("id") or f"call_{abs(hash(fn))}"
        result.append((fn, args, id_))

    # Inline JSON in content (Ollama quirk) — only if we found no structured calls.
    if not result and isinstance(message.get("content"), str):
        content = message["content"]
        calls = _all_inline_tool_calls(content)
        if calls:
            # Drop the tool-call JSON from visible content.
            message["content"] = None
            tcs = []
            for i, (name, args_json) in enumerate(calls):
                id_ = f"call_{abs(hash(name[:10]))}"
                try:
                    args = json.loads(args_json)
                except Exception:
                    args = {"_raw": args_json}
                result.append((name, args, id_))
                tcs.append(
                    {"id": id_, "type": "function",
                     "function": {"name": name, "arguments": args_json}}
                )
            message["tool_calls"] = tcs

    return result


def _all_inline_tool_calls(text):
    """Return a list of (name, args_json) for every {...} JSON tool call in text.

    Robust to markdown fences (```json ... ```) and prose surrounding the
    JSON, which the model sometimes emits."""
    calls = []
    # Find every '{' that could start a JSON object and parse it outward.
    rest = text
    start = rest.find("{")
    while start != -1:
        depth = 0
        end = None
        for i in range(start, len(rest)):
            if rest[i] == "{":
                depth += 1
            elif rest[i] == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end is None:
            break
        candidate = rest[start : end + 1]
        if looks_like_tool_call(candidate):
            try:
                calls.append(parse_tool_call(candidate))
            except Exception:
                pass
        rest = rest[end + 1 :]
        start = rest.find("{")
    return calls


def _stream_render(host, model, messages):
    """Send a streaming request and return the concatenated text. Streams to
    stdout for a nicer feel when tools are not involved in this turn."""
    url = f"{host}/v1/chat/completions"
    payload = {"model": model, "messages": messages, "stream": True}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    parts = []
    with urllib.request.urlopen(req, timeout=900) as resp:
        buffer = ""
        while True:
            chunk = resp.read(4096).decode("utf-8", errors="replace")
            if not chunk:
                break
            buffer += chunk
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                line = line.strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    d = json.loads(data)
                    delta = (d.get("choices") or [{}])[0].get("delta") or {}
                    frag = delta.get("content")
                    if frag:
                        sys.stdout.write(frag)
                        sys.stdout.flush()
                        parts.append(frag)
                except json.JSONDecodeError:
                    continue
    print()
    return "".join(parts)


def agent_turn(host, model, history):
    """Run one full agent cycle: model -> (tool loop) -> final text.

    Appends assistant tool-call + tool-result message pairs to `history`, then
    returns the final assistant text (or None if capping out)."""
    messages = history
    for _ in range(MAX_AGENT_TURNS):
        response = _post(f"{host}/v1/chat/completions", _make_request(model, messages, True))
        calls = _extract_tool_calls(response)
        if not calls:
            # No tool call: this is the final answer. Append assistant message.
            content = response["choices"][0]["message"].get("content") or ""
            history.append({"role": "assistant", "content": content})
            return content

        # Execute all tool calls found in this response, in order.
        for name, args, call_id in calls:
            print(f"  ⚙ {name} {json.dumps(args)}", flush=True)
            history.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": call_id, "type": "function",
                         "function": {"name": name, "arguments": json.dumps(args)}}
                    ],
                }
            )
            ok, output = tools.run_tool(name, args)
            history.append({"role": "tool", "tool_call_id": call_id, "content": output})
    return None  # hit the turn cap


def chat_loop(model, host=DEFAULT_HOST, system=None):
    """Run the interactive agent REPL."""
    history = []
    effective_system = system if system is not None else build_system()
    if effective_system:
        history.append({"role": "system", "content": effective_system})

    print()
    p, r = _c(GREEN + BOLD)
    print(f"{p}SuperServe agent{r} — model: {model}  (type /help, /exit or Ctrl+D)")
    print()

    while True:
        try:
            cy, cyr = _c(CYAN)
            prompt_text = input(f"{cy}You{cyr} › ")
        except EOFError:
            print()
            g, gr = _c(GREEN)
            print(f"{g}bye{gr}")
            return
        except KeyboardInterrupt:
            print()
            continue

        prompt_text = prompt_text.strip()
        if not prompt_text:
            continue
        if prompt_text.startswith("/"):
            _handle_slash(prompt_text, history, model)
            continue

        history.append({"role": "user", "content": prompt_text})
        g, gr = _c(GREEN)
        print(f"{g}SuperServe{gr} › ", end="", flush=True)
        try:
            reply = agent_turn(host, model, history)
            if reply:
                print(reply, flush=True)
            else:
                print("  (Hit the agent turn limit; let me continue if you like.)", flush=True)
        except RuntimeError as e:
            print(f"\n  ⚠  {e}")
            history.pop()  # drop the user message so they can retry
        print()


def _handle_slash(cmd, history, model):
    """Handle a /command in the agent REPL."""
    c = cmd.split()[0].lower()
    if c in ("/exit", "/quit", "/bye"):
        g, gr = _c(GREEN)
        print(f"{g}bye{gr}")
        sys.exit(0)
    if c == "/help":
        print(
            "  /help            show this help\n"
            "  /clear           clear the conversation\n"
            "  /model           show current model\n"
            "  /exit, /quit     leave the chat\n"
        )
        return
    if c == "/clear":
        keep = history[:1] if history and history[0].get("role") == "system" else []
        history.clear()
        history.extend(keep)
        print("  conversation cleared")
        return
    if c == "/model":
        print(f"  model: {model}")
        return
    print(f"  unknown command {cmd!r} (try /help)")


def ask_once(model, prompt, host=DEFAULT_HOST, system=None):
    """One-shot query with tools enabled: print the final answer to stdout."""
    history = []
    effective_system = system if system is not None else build_system()
    if effective_system:
        history.append({"role": "system", "content": effective_system})
    history.append({"role": "user", "content": prompt})
    reply = agent_turn(host, model, history)
    print(reply or "")


if __name__ == "__main__":
    chat_loop("qwen2.5-coder:14b")