"""SuperServe proxy: translate local-model tool calls into OpenAI streaming format.

Why this exists
---------------
Ollama's OpenAI-compatible /v1/chat/completions endpoint does not reliably
populate `message.tool_calls` or set `finish_reason: "tool_calls"` for models
that emit a tool call as raw JSON inside `content`. pi streams responses and
requires the structured tool-call form; without it, pi prints the JSON as
assistant text and never executes the command or examines the filesystem.

How it works
------------
This proxy sits on its own port and relays requests to Ollama. For chat
completions it buffers the (streamed) response, reassembles the content, and
then either:
  * passes the original content chunks through (ordinary text answer), or
  * emits a rewritten stream with a proper `delta.tool_calls` chunk and
    `finish_reason: "tool_calls"` so pi runs the tool.

Because we must know whether the reply is a tool call before pi sees any of it,
all output for a chat request is buffered first. Model output latency on local
hardware is small, so the delay is acceptable.

Run:  python -m superserve.proxy [--port 11435] [--upstream http://127.0.0.1:11434]
"""

import argparse
import json
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib import error as urllib_error
from urllib import request as urllib_request

DEFAULT_PORT = 11435
DEFAULT_UPSTREAM = "http://127.0.0.1:11434"

# Strip fenced code blocks and surrounding prose so a Json tool call nested in a
# ```json ... ``` fence (or wrapped in extra text) is still recognized.
HEALTH_PATH = "/superserve/health"  # answered by the proxy itself, Ollama up or not
_CODE_FENCE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?```\s*$", re.DOTALL)


def _candidate_json(text):
    """Return a string of text to test as a JSON tool call, or None."""
    if not isinstance(text, str) or not text.strip():
        return None
    m = _CODE_FENCE.match(text)
    if m:
        return m.group(1).strip()
    # If there is text before the first '{', take from the first '{' to the last '}'.
    first = text.find("{")
    last = text.rfind("}")
    if first != -1 and last != -1 and last > first:
        return text[first : last + 1].strip()
    return text.strip()


def _load_call(candidate):
    """The JSON object in candidate, or None. A tool call cut short by one
    closing brace is still taken if it already has its name and arguments."""
    try:
        return json.loads(candidate)
    except ValueError:
        pass
    if '"name"' in candidate and any(f'"{k}"' in candidate
                                     for k in ("arguments", "parameters", "args")):
        try:
            return json.loads(candidate + "}")
        except ValueError:
            return None
    return None


def looks_like_tool_call(text, tool_names=None):
    """Whether the reply is a tool call written as text. It must end with the
    call (prose may come before it, not after: then it's an answer showing an
    example), and with `tool_names` (what the request offered) name one."""
    candidate = _candidate_json(text)
    if not candidate:
        return False
    if not (candidate.startswith("{") and candidate.endswith("}")):
        return False
    if not _CODE_FENCE.match(text) and text[text.rfind("}") + 1:].strip() not in ("", "```"):
        return False
    obj = _load_call(candidate)
    return (
        isinstance(obj, dict)
        and isinstance(obj.get("name"), str)
        and ("arguments" in obj or "parameters" in obj or "args" in obj)
        and (not tool_names or obj["name"] in tool_names)
    )


def parse_tool_call(text):
    candidate = _candidate_json(text)
    obj = _load_call(candidate) if candidate is not None else None
    if not isinstance(obj, dict) or "name" not in obj:
        raise ValueError(f"not a tool call: {text!r}")
    name = obj["name"]
    raw = obj.get("arguments") or obj.get("parameters") or obj.get("args") or {}
    if isinstance(raw, str):
        # Already JSON text ("{\"command\": \"ls\"}"): don't encode it twice.
        try:
            raw = json.loads(raw) if raw.strip() else {}
        except ValueError:
            raw = {"input": raw}
    if not isinstance(raw, dict):
        raw = {"input": raw}
    return name, json.dumps(raw)


def rewrite_tool_response(body, tool_names=None):
    """Move an inline JSON tool call in a non-stream OpenAI response into
    message.tool_calls. Returns (body, changed). Does nothing if unchanged."""
    try:
        choice = body["choices"][0]
    except (KeyError, IndexError, TypeError):
        return body, False
    message = choice.get("message") or {}
    if message.get("tool_calls"):
        return body, False
    content = message.get("content")
    if not looks_like_tool_call(content, tool_names):
        return body, False
    try:
        name, args_json = parse_tool_call(content)
    except Exception:
        return body, False
    message["content"] = None
    message["tool_calls"] = [
        {
            "id": f"call_{int(time.time()*1000)}",
            "type": "function",
            "function": {"name": name, "arguments": args_json},
        }
    ]
    choice["finish_reason"] = "tool_calls"
    return body, True


def _forward(method, url, body, headers):
    req = urllib_request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib_request.urlopen(req, timeout=900) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib_error.HTTPError as e:
        # Pass the server's own answer on ("model not found", ...).
        try:
            body = e.read()
        except Exception:
            body = b""
        if not body:
            body = json.dumps({"error": {"message": str(e), "type": "upstream_error"}}).encode()
        return e.code, {"Content-Type": "application/json"}, body
    except Exception as e:
        err = json.dumps({"error": {"message": str(e), "type": "proxy_error"}}).encode()
        return 502, {"Content-Type": "application/json"}, err


def rebuild_tool_stream(original_chunks, model_name, tool_call):
    """Build an SSE byte stream that emits a darting tool_calls delta and a
    finish_reason: 'tool_calls'. `original_chunks` is the list of SSE data lines
    ('data: ...\\n\\n') already received from the upstream, used for metadata."""
    name, args_json = parse_tool_call(tool_call)
    now = int(time.time() * 1000)
    call_id = f"call_{now}"
    chunks = []
    chunks.append(
        json.dumps(
            {
                "id": f"chatcmpl-{now}",
                "object": "chat.completion.chunk",
                "created": now // 1000,
                "model": model_name or "local",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": ""},
                        "finish_reason": None,
                    }
                ],
            }
        )
    )
    # Standard OpenAI streaming: an initial tool_call delta with the function name,
    # then argument fragments. We send it in one chunk for simplicity.
    chunks.append(
        json.dumps(
            {
                "id": f"chatcmpl-{now}",
                "object": "chat.completion.chunk",
                "created": now // 1000,
                "model": model_name or "local",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": call_id,
                                    "type": "function",
                                    "function": {"name": name, "arguments": args_json},
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            }
        )
    )
    chunks.append(
        json.dumps(
            {
                "id": f"chatcmpl-{now}",
                "object": "chat.completion.chunk",
                "created": now // 1000,
                "model": model_name or "local",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            }
        )
    )
    out = b"".join(f"data: {c}\n\n".encode() for c in chunks)
    out += b"data: [DONE]\n\n"
    return out


class ProxyHandler(BaseHTTPRequestHandler):
    upstream = DEFAULT_UPSTREAM
    protocol_version = "HTTP/1.1"

    def _upstream_url(self):
        return f"{self.upstream}{self.path}"

    def _is_chat(self):
        return self.path.rstrip("/") in (
            "/v1/chat/completions",
            "/v1/chat/completions/",
        )

    def _handle_chat(self, body):
        # Determine whether the client asked for streaming.
        try:
            req_obj = json.loads(body)
        except Exception:
            req_obj = {}
        if not isinstance(req_obj, dict):
            req_obj = {}  # valid JSON but not a request: forwarded as it is
        want_stream = bool(req_obj.get("stream"))
        tools = req_obj.get("tools")
        tool_names = {((t or {}).get("function") or {}).get("name")
                      for t in tools or [] if isinstance(t, dict)} - {None} or None

        out_headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        if self.headers.get("Authorization"):
            out_headers["Authorization"] = self.headers["Authorization"]

        status, _, resp = _forward("POST", self._upstream_url(), body, out_headers)
        if status != 200:
            self._respond(status, resp, "application/json")
            return

        # Parse the upstream response. It may be a JSON body or an SSE stream.
        if want_stream:
            self._respond_stream_with_tool_rewrite(resp, tool_names)
        else:
            try:
                obj = json.loads(resp)
            except Exception:
                self._respond(200, resp, "application/json")
                return
            obj, changed = rewrite_tool_response(obj, tool_names)
            if changed:
                resp = json.dumps(obj).encode()
            self._respond(status, resp, "application/json")

    def _respond_stream_with_tool_rewrite(self, sse_bytes, tool_names=None):
        """Parse an SSE stream, buffer content, and rewrite a tool call if present."""
        chunks = []          # data lines as bytes (without leading "data: ")
        content_parts = []
        model_name = "local"
        for line in sse_bytes.split(b"\n"):
            line = line.rstrip(b"\r")
            if not line.startswith(b"data:"):
                continue
            data = line[5:].lstrip()
            if not data:
                continue
            if data == b"[DONE]":
                chunks.append((None, b"[DONE]"))
                continue
            try:
                obj = json.loads(data)
            except Exception:
                continue
            if obj.get("model"):
                model_name = obj["model"]
            try:
                delta = (obj.get("choices") or [{}])[0].get("delta") or {}
                c = delta.get("content")
                if c:
                    content_parts.append(c)
            except Exception:
                pass
            chunks.append((obj, data))

        text = "".join(content_parts)
        is_call = looks_like_tool_call(text, tool_names)
        sys.stderr.write(f"[proxy] stream content len={len(text)} tool={is_call}\n")
        out = None
        if is_call:
            sys.stderr.write("[proxy] rewriting stream as tool call\n")
            try:
                out = rebuild_tool_stream(chunks, model_name, text)
            except ValueError:
                out = None  # not a call after all: pass the text on as it is
        if out is None:
            # Ordinary text: replay original data lines verbatim.
            out = b""
            for obj, data in chunks:
                if obj is None and data == b"[DONE]":
                    out += b"data: [DONE]\n\n"
                else:
                    out += b"data: " + data + b"\n\n"
            if not out.endswith(b"[DONE]\n\n"):
                out += b"data: [DONE]\n\n"
        self._respond(200, out, "text/event-stream")

    def _respond(self, status, body, ctype):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            self.wfile.write(body)
            self.wfile.flush()
        except BrokenPipeError:
            pass

    def _proxy(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        if self._is_chat():
            self._handle_chat(body)
        else:
            out_headers = {"Content-Type": "application/json"}
            if self.headers.get("Authorization"):
                out_headers["Authorization"] = self.headers["Authorization"]
            status, _, resp = _forward(self.command, self._upstream_url(), body, out_headers)
            self._respond(status, resp, "application/json")

    def do_POST(self):
        self._proxy()

    def do_GET(self):
        if self.path.rstrip("/") == HEALTH_PATH:
            self._respond(200, json.dumps({"ok": True, "service": "superserve-proxy"}).encode(),
                          "application/json")
            return
        self._proxy()

    def log_message(self, fmt, *args):
        sys.stderr.write(f"[proxy] {self.command} {self.path}\n")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="superserve-proxy")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--upstream", default=DEFAULT_UPSTREAM)
    args = parser.parse_args(argv)

    ProxyHandler.upstream = args.upstream
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), ProxyHandler)
    print(f"SuperServe proxy on 127.0.0.1:{args.port} -> {args.upstream}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nproxy stopped")
        sys.exit(0)


if __name__ == "__main__":
    main()