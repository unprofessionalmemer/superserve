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
from urllib import request as urllib_request

DEFAULT_PORT = 11435
DEFAULT_UPSTREAM = "http://127.0.0.1:11434"

# Strip fenced code blocks and surrounding prose so a Json tool call nested in a
# ```json ... ``` fence (or wrapped in extra text) is still recognized.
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


def looks_like_tool_call(text):
    candidate = _candidate_json(text)
    if not candidate:
        return False
    if not (candidate.startswith("{") and candidate.endswith("}")):
        return False
    try:
        obj = json.loads(candidate)
    except Exception:
        # A partial JSON tool call (truncated) may still be actionable if it
        # already carries the name and at least a partial arguments object.
        if '"name"' in candidate and ('"arguments"' in candidate or '"parameters"' in candidate or '"args"' in candidate):
            try:
                obj = json.loads(candidate + "}")
            except Exception:
                return False
        else:
            return False
    return (
        isinstance(obj, dict)
        and isinstance(obj.get("name"), str)
        and ("arguments" in obj or "parameters" in obj or "args" in obj)
    )


def parse_tool_call(text):
    candidate = _candidate_json(text)
    if candidate is None:
        raise ValueError(f"not a tool call: {text!r}")
    obj = json.loads(candidate)
    name = obj["name"]
    raw = obj.get("arguments") or obj.get("parameters") or obj.get("args") or {}
    if isinstance(raw, (dict, list)):
        args_json = json.dumps(raw)
    else:
        args_json = json.dumps(raw)
    return name, args_json


def rewrite_tool_response(body):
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
    if not looks_like_tool_call(content):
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
        want_stream = bool(req_obj.get("stream"))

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
            self._respond_stream_with_tool_rewrite(resp)
        else:
            try:
                obj = json.loads(resp)
            except Exception:
                self._respond(200, resp, "application/json")
                return
            obj, changed = rewrite_tool_response(obj)
            if changed:
                resp = json.dumps(obj).encode()
            self._respond(status, resp, "application/json")

    def _respond_stream_with_tool_rewrite(self, sse_bytes):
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
        sys.stderr.write(f"[proxy] stream content len={len(text)} text={text[:200]!r} tool={looks_like_tool_call(text)}\n")
        if looks_like_tool_call(text):
            sys.stderr.write("[proxy] rewriting stream as tool call\n")
            out = rebuild_tool_stream(chunks, model_name, text)
        else:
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