"""Cloud models: OpenAI, Anthropic, Gemini and others, with your own API keys.

A cloud model is named "provider/model", e.g. "openai/gpt-5" or
"anthropic/claude-sonnet-5-5". Every provider here speaks the OpenAI chat
completions format, so SuperServe sends the same requests it sends Ollama,
just to another address with the key attached.

Keys come from the provider's usual environment variable (OPENAI_API_KEY, ...)
or from $XDG_CONFIG_HOME/superserve/keys.json, which only you can read
(`superserve keys set openai`).

Custom providers are any other service that speaks the same format, such as
Together, Azure, a company gateway, or a local LM Studio / llama.cpp / vLLM
server: `superserve providers add NAME URL`. They are kept in keys.json too,
with their address, optional key, key variable, extra headers and whether
their models see images. Adding one with a built-in name (openai, ...) points
that provider at another address, e.g. a proxy.
"""

import re

import json
import os
import urllib.error
import urllib.request

from . import __version__, config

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
    "freegate": ("https://api.firesafety.men/v1", ("FREEGATE_API_KEY",), "FreeGate", None),
    "huggingface": ("https://router.huggingface.co/v1",
                    ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_API_KEY"),
                    "Hugging Face", None),
}

# FreeGate models that see images (the rest refuse them).
FREEGATE_VISION = {"qwen38"}

# Providers that only take max_completion_tokens.
_NEW_TOKEN_LIMIT = {"openai", "freegate"}
ALIASES = {"google": "gemini", "claude": "anthropic", "grok": "xai", "hf": "huggingface"}

# Public lists of a provider's models, saying what each takes in and (Hugging
# Face) whether any of its hosts runs tools.
_CATALOGS = {"openrouter": "https://openrouter.ai/api/v1/models",
             "huggingface": "https://router.huggingface.co/v1/models"}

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


def _entry(provider):
    entry = _stored().get(provider)
    return entry if isinstance(entry, dict) else {}


def is_custom(provider):
    """Added by the user (not built in), or a built-in one given another address."""
    return bool(_entry(canonical(provider)).get("url"))


def known():
    """Every provider a model name can start with: built in, then added ones."""
    return list(PROVIDERS) + [p for p, v in _stored().items()
                              if p not in PROVIDERS and isinstance(v, dict) and v.get("url")]


_NAME = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
_HEADER = re.compile(r"^[A-Za-z0-9-]+$")


def add_provider(name, url, key=None, label=None, key_env=None, no_key=False,
                 vision=None, headers=None):
    """Add (or change) a custom provider. Returns its name. Settings not
    given are kept from an earlier definition."""
    name = canonical(name)
    if not _NAME.match(name or ""):
        raise ValueError(f"{name!r} isn't a usable provider name: use lowercase letters, "
                         "digits, - _ or .")
    url = (url or "").strip().rstrip("/")
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"the address must start with http:// or https:// (got {url!r})")
    for k, _v in (headers or {}).items():
        if not _HEADER.match(k):
            raise ValueError(f"{k!r} isn't a usable header name")
    data = _stored()
    entry = dict(data.get(name) or {})
    entry["url"] = url
    if key:
        entry["key"] = key.strip()
    if label:
        entry["label"] = label
    if key_env:
        entry["key_env"] = key_env.strip()
    if no_key:
        entry["no_key"] = True
        entry.pop("key", None)
    elif key or key_env:
        entry.pop("no_key", None)
    if vision is not None:
        entry["vision"] = bool(vision)
    if headers:
        entry["headers"] = {**entry.get("headers", {}), **headers}
    data[name] = entry
    _write(data)
    return name


def remove_provider(name):
    """Forget a custom provider and its key (a built-in one goes back to its
    usual address). False if there was nothing to remove."""
    return remove_key(name)


def describe(provider):
    """What `providers` lists about one provider; header values are masked."""
    provider = canonical(provider)
    entry = _entry(provider)
    key, source = key_for(provider)
    return {
        "name": provider,
        "label": label(provider),
        "url": _url_of(provider),
        "built_in": provider in PROVIDERS,
        "custom": bool(entry.get("url")),
        "key": mask(key) if key else None,
        "key_from": source,
        "needs_key": needs_key(provider),
        "key_env": env_vars(provider),
        "vision": _sees(provider),
        "headers": {k: mask(v) for k, v in (entry.get("headers") or {}).items()},
    }


def set_key(provider, key, url=None):
    provider = canonical(provider)
    if not provider or "/" in provider or ":" in provider:
        raise ValueError(f"{provider!r} isn't a usable provider name")
    if provider not in PROVIDERS and not url and not _url_of(provider):
        raise ValueError(f"{provider} isn't a provider SuperServe knows "
                         f"({', '.join(known())}); add another OpenAI-compatible service "
                         f"with: superserve providers add {provider} <address>")
    if url and not url.startswith(("http://", "https://")):
        raise ValueError(f"the address must start with https:// or http:// (got {url!r})")
    data = _stored()
    entry = dict(data.get(provider) or {})
    if key:
        entry["key"] = key.strip()
        entry.pop("no_key", None)
    if url:
        entry["url"] = url.rstrip("/")
    data[provider] = entry
    _write(data)
    return provider


def forget_key(provider):
    """Drop only the saved key, keeping a custom provider's other settings."""
    provider = canonical(provider)
    data = _stored()
    entry = data.get(provider)
    if not isinstance(entry, dict) or "key" not in entry:
        return False
    del entry["key"]
    if entry:
        data[provider] = entry
    else:
        del data[provider]
    _write(data)
    return True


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
    for var in env_vars(provider):
        if os.environ.get(var):
            return os.environ[var].strip(), var
    key = _entry(provider).get("key")
    return (key, "keys.json") if key else (None, None)


def needs_key(provider):
    """False for a provider added with --no-key (a local server, say)."""
    return not _entry(canonical(provider)).get("no_key")


def usable(provider):
    return not needs_key(provider) or bool(key_for(provider)[0])


def mask(key):
    if not key:
        return ""
    return key[:3] + "…" + key[-4:] if len(key) > 12 else "…" + key[-2:]


def _url_of(provider):
    entry = _entry(provider)
    if entry.get("url"):
        return entry["url"]
    return PROVIDERS[provider][0] if provider in PROVIDERS else None


def label(provider):
    custom = _entry(provider).get("label")
    if custom:
        return custom
    return PROVIDERS[provider][2] if provider in PROVIDERS else provider


def env_vars(provider):
    own = _entry(provider).get("key_env")
    return ((own,) if own else ()) + tuple(PROVIDERS.get(provider, (None, ()))[1])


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
    if provider and not usable(provider):
        raise KeyMissing(missing_key_message(model))


def headers(provider):
    key, _ = key_for(provider)
    # Say who's asking: Cloudflare-fronted APIs (FreeGate, ...) refuse
    # Python's default User-Agent with error 1010.
    out = {"User-Agent": f"SuperServe/{__version__}"}
    if key:
        out["Authorization"] = f"Bearer {key}"
    if provider == "anthropic" and key:
        out["x-api-key"] = key
        out["anthropic-version"] = "2023-06-01"
    if provider == "openrouter":
        out["X-Title"] = "SuperServe"
    out.update(_entry(provider).get("headers") or {})
    return out


# Gemini wants each reply's thought signature back on its first tool call.
# Calls SuperServe made itself (questions found in text, code it carried out)
# have none, so they get the value Google documents for that case.
_GEMINI_HOST = "generativelanguage.googleapis.com"
_NO_SIGNATURE = {"google": {"thought_signature": "skip_thought_signature_validator"}}


def _clean(message, gemini=False):
    out = {k: message[k] for k in _MESSAGE_FIELDS if k in message}
    if out.get("tool_calls"):
        if gemini:
            calls = [dict(tc) for tc in out["tool_calls"]]
            if not any(tc.get("extra_content") for tc in calls):
                calls[0]["extra_content"] = _NO_SIGNATURE
        else:  # only the standard fields: strict providers refuse others
            calls = [{k: tc[k] for k in ("id", "type", "function") if k in tc}
                     for tc in out["tool_calls"]]
        out["tool_calls"] = calls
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
    if not usable(provider):
        raise KeyMissing(missing_key_message(payload["model"]))
    body = {k: v for k, v in payload.items() if k in _PAYLOAD_FIELDS}
    body["model"] = name
    gemini = _GEMINI_HOST in (_url_of(provider) or "")
    body["messages"] = [_clean(m, gemini) for m in payload.get("messages", [])]
    if provider in _NEW_TOKEN_LIMIT and "max_tokens" in body:
        # Newer OpenAI models (and FreeGate) only take the new name.
        body["max_completion_tokens"] = body.pop("max_tokens")
    return f"{_url_of(provider)}/chat/completions", headers(provider), body


# ---------------------------------------------------------------------------
# What a cloud model can do, and which models a provider has
# ---------------------------------------------------------------------------

_VISION = {}


def _catalog(provider):
    """{model id: {"vision": bool, "tools": bool or None}} from the provider's
    public list; cached for the session, {} if it can't be read."""
    if provider not in _VISION:
        req = urllib.request.Request(_CATALOGS[provider],
                                     headers={"User-Agent": f"SuperServe/{__version__}"})
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                data = json.loads(r.read().decode()).get("data") or []
        except Exception:
            return {}
        models = {}
        for m in data:
            hosts = m.get("providers")
            tools = (any(h.get("supports_tools") for h in hosts if isinstance(h, dict))
                     if isinstance(hosts, list) and hosts else None)
            models[m.get("id")] = {
                "vision": "image" in ((m.get("architecture") or {}).get("input_modalities") or []),
                "tools": tools}
        _VISION[provider] = models
    return _VISION[provider]


def _base_name(provider, name):
    """Hugging Face names may pick a host or policy: org/model:together, :fastest."""
    if provider == "huggingface" and name and ":" in name:
        return name.split(":", 1)[0]
    return name


def _sees(provider, name=None):
    own = _entry(provider).get("vision")
    if own is not None:
        return own
    sees = PROVIDERS.get(provider, (None, None, None, False))[3]
    if sees is None and provider in _CATALOGS:
        if not name:
            return None
        return bool(_catalog(provider).get(_base_name(provider, name), {}).get("vision"))
    if sees is None and provider == "freegate":
        return name in FREEGATE_VISION if name else None
    return bool(sees)


def capabilities(model):
    """Like Ollama's capability list. Cloud models use tools and do their own
    reasoning (so they aren't asked for a written plan); whether they see
    images depends on the provider."""
    provider, name = split(model)
    caps = ["completion", "tools", "thinking"]
    if provider == "huggingface" and name:
        known_model = _catalog(provider).get(_base_name(provider, name))
        if known_model and known_model["tools"] is False:  # no host runs tools for it
            caps.remove("tools")
    if _sees(provider, name):
        caps.append("vision")
    return caps


def list_models(provider, timeout=10):
    """The model ids a provider offers (needs the key)."""
    provider = canonical(provider)
    if provider not in known():
        raise ValueError(f"unknown provider {provider!r} (known: {', '.join(known())})")
    if not usable(provider):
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
