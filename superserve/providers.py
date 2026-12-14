"""Cloud models: OpenAI, Anthropic, Gemini and others, with your own API keys.

A cloud model is named "provider/model", e.g. "openai/gpt-5" or
"anthropic/claude-sonnet-5-5". Every provider here speaks the OpenAI chat
completions format, so SuperServe sends the same requests it sends Ollama,
just to another address with the key attached.

Keys come from the provider's usual environment variable (OPENAI_API_KEY, ...)
or from $XDG_CONFIG_HOME/superserve/keys.json, which only you can read
(`superserve keys set openai`). Other OpenAI-compatible services can be added
with a name and an address: `superserve keys set together --url https://...`.
"""

import json
import os
import urllib.error
import urllib.request

from . import config

# name: (address, environment variables for the key, label, sees images)
PROVIDERS = {
    "openai": ("https://api.openai.com/v1", ("OPENAI_API_KEY",), "OpenAI", True),
    "anthropic": ("https://api.anthropic.com/v1", ("ANTHROPIC_API_KEY",), "Anthropic", True),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai",
               ("GEMINI_API_KEY", "GOOGLE_API_KEY"), "Google Gemini", True),
    "openrouter": ("https://openrouter.ai/api/v1", ("OPENROUTER_API_KEY",), "OpenRouter", None),
    "groq": ("https://api.groq.com/openai/v1", ("GROQ_API_KEY",), "Groq", False),
    "deepseek": ("https://api.deepseek.com/v1", ("DEEPSEEK_API_KEY",), "DeepSeek", False),
    "mistral": ("https://api.mistral.ai/v1", ("MISTRAL_API_KEY",), "Mistral", False),
    "xai": ("https://api.x.ai/v1", ("XAI_API_KEY",), "xAI", True),
}
ALIASES = {"google": "gemini", "claude": "anthropic", "grok": "xai"}

# Fields of a message every provider accepts; SuperServe's own (references,
# ...) are left out.
_MESSAGE_FIELDS = ("role", "content", "tool_calls", "tool_call_id", "name")
_PAYLOAD_FIELDS = ("model", "messages", "stream", "stream_options", "tools",
                   "max_tokens", "temperature")


class KeyMissing(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Keys
# ---------------------------------------------------------------------------

def keys_path():
    return config.config_dir() / "keys.json"


def _stored():
    try:
        data = json.loads(keys_path().read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _write(data):
    path = keys_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=2)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def canonical(provider):
    provider = (provider or "").strip().lower()
    return ALIASES.get(provider, provider)


def known():
    """Every provider a model name can start with: built in, then added ones."""
    return list(PROVIDERS) + [p for p, v in _stored().items()
                              if p not in PROVIDERS and isinstance(v, dict) and v.get("url")]


def set_key(provider, key, url=None):
    provider = canonical(provider)
    if not provider or "/" in provider or ":" in provider:
        raise ValueError(f"{provider!r} isn't a usable provider name")
    if provider not in PROVIDERS and not url and not _url_of(provider):
        raise ValueError(f"{provider} isn't a provider SuperServe knows "
                         f"({', '.join(PROVIDERS)}); for another OpenAI-compatible service "
                         f"give its address with --url")
    if url and not url.startswith(("http://", "https://")):
        raise ValueError(f"the address must start with https:// (got {url!r})")
    data = _stored()
    entry = dict(data.get(provider) or {})
    if key:
        entry["key"] = key.strip()
    if url:
        entry["url"] = url.rstrip("/")
    data[provider] = entry
    _write(data)
    return provider


def remove_key(provider):
    provider = canonical(provider)
    data = _stored()
    if provider not in data:
        return False
    del data[provider]
    _write(data)
    return True


def key_for(provider):
    """(key, where it came from) or (None, None)."""
    provider = canonical(provider)
    for var in PROVIDERS.get(provider, (None, ()))[1]:
        if os.environ.get(var):
            return os.environ[var].strip(), var
    key = (_stored().get(provider) or {}).get("key")
    return (key, "keys.json") if key else (None, None)


def mask(key):
    if not key:
        return ""
    return key[:3] + "…" + key[-4:] if len(key) > 12 else "…" + key[-2:]


def _url_of(provider):
    entry = _stored().get(provider) or {}
    if entry.get("url"):
        return entry["url"]
    return PROVIDERS[provider][0] if provider in PROVIDERS else None


def label(provider):
    return PROVIDERS[provider][2] if provider in PROVIDERS else provider


def env_vars(provider):
    return PROVIDERS.get(provider, (None, ()))[1]


def summary():
    """[(provider, label, masked key or None, where from)] for every provider
    that has a key, or is built in."""
    rows = []
    for p in known():
        key, source = key_for(p)
        rows.append((p, label(p), mask(key) if key else None, source))
    return rows


# ---------------------------------------------------------------------------
# Model names
# ---------------------------------------------------------------------------

def split(model):
    """("openai", "gpt-5") for "openai/gpt-5"; (None, model) for an Ollama model."""
    if not model or "/" not in model:
        return None, model
    head, rest = model.split("/", 1)
    provider = canonical(head)
    if rest and provider in known():
        return provider, rest
    return None, model


def is_cloud(model):
    return split(model)[0] is not None


def missing_key_message(model):
    provider, _ = split(model)
    env = env_vars(provider)
    hint = f" (or set {env[0]})" if env else ""
    name = label(provider)
    article = "an" if name[:1].lower() in "aeiou" else "a"
    return f"{model} needs {article} {name} API key: superserve keys set {provider}{hint}"


def check(model):
    """Raise KeyMissing if a cloud model has no key."""
    provider, _ = split(model)
    if provider and not key_for(provider)[0]:
        raise KeyMissing(missing_key_message(model))


def headers(provider):
    key, _ = key_for(provider)
    out = {"Authorization": f"Bearer {key}"}
    if provider == "anthropic":
        out["x-api-key"] = key
        out["anthropic-version"] = "2023-06-01"
    if provider == "openrouter":
        out["X-Title"] = "SuperServe"
    return out


def _clean(message):
    out = {k: message[k] for k in _MESSAGE_FIELDS if k in message}
    content = out.get("content")
    if (out.get("role") == "assistant" and not out.get("tool_calls")
            and (content is None or (isinstance(content, str) and not content.strip()))):
        out["content"] = "(no reply)"  # some providers refuse empty messages
    return out


def route(url, payload):
    """Where a chat request goes: (url, headers, payload). Ollama models are
    left alone; cloud models go to their provider with the key attached."""
    provider, name = split(payload.get("model"))
    if provider is None:
        return url, {}, payload
    if not key_for(provider)[0]:
        raise KeyMissing(missing_key_message(payload["model"]))
    body = {k: v for k, v in payload.items() if k in _PAYLOAD_FIELDS}
    body["model"] = name
    body["messages"] = [_clean(m) for m in payload.get("messages", [])]
    if provider == "openai" and "max_tokens" in body:
        # Newer OpenAI models only take the new name.
        body["max_completion_tokens"] = body.pop("max_tokens")
    return f"{_url_of(provider)}/chat/completions", headers(provider), body


# ---------------------------------------------------------------------------
# What a cloud model can do, and which models a provider has
# ---------------------------------------------------------------------------

_VISION = {}


def _openrouter_sees(name):
    """OpenRouter lists what each model takes in; cached for the session."""
    if "models" not in _VISION:
        try:
            with urllib.request.urlopen("https://openrouter.ai/api/v1/models", timeout=5) as r:
                data = json.loads(r.read().decode()).get("data") or []
            _VISION["models"] = {m.get("id"): "image" in ((m.get("architecture") or {})
                                                         .get("input_modalities") or [])
                                 for m in data}
        except Exception:
            return False
    return bool(_VISION["models"].get(name))


def capabilities(model):
    """Like Ollama's capability list. Cloud models use tools and do their own
    reasoning (so they aren't asked for a written plan); whether they see
    images depends on the provider."""
    provider, name = split(model)
    caps = ["completion", "tools", "thinking"]
    sees = PROVIDERS.get(provider, (None, None, None, False))[3]
    if sees is None and provider == "openrouter":
        sees = _openrouter_sees(name)
    if sees:
        caps.append("vision")
    return caps


def list_models(provider, timeout=10):
    """The model ids a provider offers (needs the key)."""
    provider = canonical(provider)
    if provider not in known():
        raise ValueError(f"unknown provider {provider!r} (known: {', '.join(known())})")
    if not key_for(provider)[0]:
        raise KeyMissing(f"no {label(provider)} API key: superserve keys set {provider}")
    req = urllib.request.Request(f"{_url_of(provider)}/models", headers=headers(provider))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{label(provider)} said {e.code}"
                           + (": check the key (superserve keys set "
                              f"{provider})" if e.code in (401, 403) else "")) from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"couldn't reach {label(provider)} ({e.reason})") from e
    items = data.get("data") if isinstance(data, dict) else data
    ids = []
    for m in items or []:
        mid = m.get("id") if isinstance(m, dict) else None
        if mid:
            ids.append(mid.removeprefix("models/"))
    return sorted(ids)


def error_hint(provider, code):
    """A next step for an error from a provider."""
    if code in (401, 403):
        return f" Check the {label(provider)} key: superserve keys set {provider}"
    if code == 404:
        return f" See the models it has: superserve models cloud {provider}"
    if code == 429:
        return " The provider is limiting requests or the account is out of credit."
    return ""
