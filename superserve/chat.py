"""Standalone interactive chat for SuperServe, no pi required.

A minimal but pleasant REPL that talks to the local Ollama server over its
OpenAI-compatible API and streams tokens to the terminal. Supports a system
prompt, conversation memory, and a few `/` slash commands.
"""

import json
import shutil
import sys
import urllib.request

DEFAULT_HOST = "http://127.0.0.1:11434"

# ANSI colors (only used when stdout is a TTY).
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
MAGENTA = "\033[35m"
BOLD = "\033[1m"
RESET = "\033[0m"

DEFAULT_SYSTEM = (
    "You are SuperServe, a helpful local AI coding assistant running entirely on "
    "this computer. Answer questions directly and write clear, working code. "
    "Keep responses concise unless the user asks for detail."
)


def _c(*codes):
    """Return ANSI codes if stdout is a TTY, else empty strings."""
    if not sys.stdout.isatty():
        return ("", "")
    return ("".join(codes), RESET)


def user_prompt():
    p, r = _c(CYAN + BOLD)
    return f"{p}You{r}"


def assistant_label():
    p, r = _c(GREEN + BOLD)
    return f"{p}SuperServe{r}"


def _chat_stream(host, model, messages, on_token):
    """Send a chat request to Ollama's OpenAI API and stream tokens.

    Yields nothing; calls on_token(str) for each content fragment and returns the
    full message dict. Raises RuntimeError on transport or API errors.
    """
    url = f"{host}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            buffer = ""
            accumulated = []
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
                        return "".join(accumulated)
                    try:
                        obj = json.loads(data)
                        delta = (obj.get("choices") or [{}])[0].get("delta") or {}
                        frag = delta.get("content")
                        if frag:
                            on_token(frag)
                            accumulated.append(frag)
                    except json.JSONDecodeError:
                        continue
        return "".join(accumulated)
    except urllib.error.HTTPError as e:
        try:
            detail = json.loads(e.read().decode())
            msg = detail.get("error", {}).get("message", str(e))
        except Exception:
            msg = str(e)
        raise RuntimeError(f"API error {e.code}: {msg}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Could not reach {host} ({e.reason}). Run `superserve up`.") from e


def chat_loop(model, host=DEFAULT_HOST, system=DEFAULT_SYSTEM):
    """Run the interactive REPL. Returns None; the caller handles SystemExit."""
    history = []
    if system:
        history.append({"role": "system", "content": system})

    print()
    p, r = _c(GREEN + BOLD)
    print(f"{p}SuperServe chat{r} — model: {model}  (type /help, /exit or Ctrl+D)")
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
            if _handle_slash(prompt_text, history, model):
                continue
            else:
                continue

        history.append({"role": "user", "content": prompt_text})

        g, gr = _c(GREEN)
        print(f"{g}SuperServe{gr} › ", end="", flush=True)
        try:
            reply = _chat_stream(
                host, model, history, on_token=lambda t: (sys.stdout.write(t), sys.stdout.flush())
            )
            print()
        except RuntimeError as e:
            print(f"\n  ⚠  {e}")
            history.pop()  # drop the user message so they can retry
            continue

        history.append({"role": "assistant", "content": reply})
        print()


def _handle_slash(cmd, history, model):
    """Handle a /command. Return True to continue the outer loop, False to quit."""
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
            "  Ctrl+D           leave the chat\n"
        )
        return True
    if c == "/clear":
        # keep the leading system message (if any) and drop everything else.
        if history and history[0].get("role") == "system":
            keep = history[:1]
            history.clear()
            history.extend(keep)
        else:
            history.clear()
        print("  conversation cleared")
        return True
    if c == "/model":
        print(f"  model: {model}")
        return True
    print(f"  unknown command {cmd!r} (try /help)")
    return True


def ask_once(model, prompt, host=DEFAULT_HOST, system=DEFAULT_SYSTEM):
    """One-shot query: print the assistant's answer to stdout.

    Used by `superserve ask` for non-interactive use.
    """
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    reply = _chat_stream(host, model, messages, on_token=lambda t: None)
    print(reply)


if __name__ == "__main__":
    chat_loop("qwen2.5-coder:14b")