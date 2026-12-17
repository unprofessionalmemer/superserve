"""Hugging Face models, run locally through Ollama.

Ollama downloads GGUF models straight from Hugging Face when the name starts
with hf.co/ (e.g. hf.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M). This
module finds such models (`superserve models search`) and, when no
quantization is given, picks the biggest one that fits the GPU with room for
the context window (`superserve models pull hf.co/<user>/<repo>`).

(Hugging Face's hosted models are a cloud provider instead: huggingface/<model>,
see providers.py.)
"""

import glob
import json
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from . import __version__

HUB = "https://huggingface.co"
GB = 1024 ** 3

# Room left on the GPU for the context window and the runtime (the 48k-token
# default window took about 1.3 GB on top of a 9B model).
HEADROOM = 2 * GB

# Quantizations from best to smallest: the first that fits is picked.
PREFERENCE = ("Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q4_K_M", "IQ4_XS", "Q4_K_S", "Q4_0",
              "Q3_K_L", "Q3_K_M", "IQ3_M", "Q3_K_S", "IQ3_XS", "Q2_K")
DEFAULT_QUANT = "Q4_K_M"

_QUANT = re.compile(r"[._-]((?:i?q\d[a-z0-9_]*)|bf16|f16|f32)\.gguf$", re.I)
_SHARD = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.I)
_REPO = re.compile(r"^[\w.-]+/[\w.-]+$")


class HFError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------

def parse(name):
    """("user/repo", "Q4_K_M" or None) for hf.co/user/repo[:quant], a
    huggingface.co address or link; None for anything else."""
    text = (name or "").strip()
    text = re.sub(r"^https?://", "", text)
    for prefix in ("hf.co/", "huggingface.co/", "www.huggingface.co/"):
        if text.lower().startswith(prefix):
            text = text[len(prefix):]
            break
    else:
        return None
    text = text.split("?", 1)[0].split("#", 1)[0]
    quant = None
    if ":" in text:
        text, quant = text.split(":", 1)
    parts = text.strip("/").split("/")
    if len(parts) < 2:
        return None
    repo = "/".join(parts[:2])  # drop /tree/main, /blob/... from links
    if not _REPO.match(repo):
        return None
    return repo, (quant.upper() if quant else None)


def ollama_name(repo, quant=None):
    return f"hf.co/{repo}" + (f":{quant}" if quant else "")


# ---------------------------------------------------------------------------
# The Hub
# ---------------------------------------------------------------------------

def _get(url, timeout=15):
    req = urllib.request.Request(url, headers={"User-Agent": f"SuperServe/{__version__}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise HFError("no such model on Hugging Face") from e
        if e.code in (401, 403):
            raise HFError("Hugging Face wants a sign-in for this model (it may be "
                          "gated or private)") from e
        raise HFError(f"Hugging Face said {e.code}") from e
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise HFError(f"couldn't reach Hugging Face ({getattr(e, 'reason', e)})") from e


def search(query, limit=10):
    """GGUF models matching a search, most downloaded first."""
    params = urllib.parse.urlencode({"search": query, "filter": "gguf", "sort": "downloads",
                                     "direction": "-1", "limit": limit})
    found = _get(f"{HUB}/api/models?{params}")
    return [{"id": m.get("id") or m.get("modelId"), "downloads": m.get("downloads") or 0,
             "likes": m.get("likes") or 0} for m in found if m.get("id") or m.get("modelId")]


def quants(siblings):
    """[(quant, size, file)] of the single-file GGUFs in a repo, smallest first.
    (Split files and vision projectors can't be pulled on their own.)"""
    out, seen = [], set()
    for s in siblings or []:
        name = s.get("rfilename", "")
        if not name.lower().endswith(".gguf") or _SHARD.search(name) or "mmproj" in name.lower():
            continue
        m = _QUANT.search(name)
        if not m:
            continue
        quant = m.group(1).upper()
        if quant in seen:
            continue
        seen.add(quant)
        out.append((quant, s.get("size") or 0, name))
    return sorted(out, key=lambda q: q[1])


def details(repo):
    """What a repo offers: its quantizations, whether its chat template
    supports tools (None if it doesn't say), size and context length."""
    data = _get(f"{HUB}/api/models/{repo}?blobs=true")
    gguf = data.get("gguf") or {}
    template = gguf.get("chat_template")
    if isinstance(template, list):  # several named templates
        template = " ".join(t.get("template", "") for t in template if isinstance(t, dict))
    return {
        "id": data.get("id") or repo,
        "files": quants(data.get("siblings")),
        "tools": ("tools" in template) if isinstance(template, str) and template else None,
        "params": gguf.get("total"),
        "context_length": gguf.get("context_length"),
        "gated": bool(data.get("gated")),
        "downloads": data.get("downloads") or 0,
        "likes": data.get("likes") or 0,
    }


# ---------------------------------------------------------------------------
# What fits
# ---------------------------------------------------------------------------

def vram_bytes():
    """The graphics card's memory, or None if it can't be told. On Apple
    silicon, the share of memory the GPU can use."""
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total",
                                  "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout
            sizes = [int(x) for x in out.split() if x.strip().isdigit()]
            if sizes:
                return max(sizes) * 1024 ** 2
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    amd = []
    for path in glob.glob("/sys/class/drm/card*/device/mem_info_vram_total"):
        try:
            amd.append(int(open(path).read().strip()))
        except (OSError, ValueError):
            pass
    if amd:
        return max(amd)
    if sys.platform == "darwin":
        try:
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True,
                                 text=True, timeout=5).stdout.strip()
            return int(int(out) * 0.66)
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return None


def choose(files, vram=None):
    """(quant, size, fits) to download: the best that fits the GPU with room
    for the context window. Without a known GPU, Q4_K_M. None if the repo has
    no single-file GGUF."""
    if not files:
        return None
    by_quant = {q: (q, size) for q, size, _ in files}
    if vram is None:
        if DEFAULT_QUANT in by_quant:
            return (*by_quant[DEFAULT_QUANT], None)
        return (*min(by_quant.values(), key=lambda qs: abs(qs[1] - 5 * GB)), None)
    budget = vram - HEADROOM
    for quant in PREFERENCE:
        if quant in by_quant and by_quant[quant][1] <= budget:
            return (*by_quant[quant], True)
    others = [(q, size) for q, size, _ in files if size <= budget]
    if others:
        return (*max(others, key=lambda qs: qs[1]), True)
    smallest = files[0]
    return smallest[0], smallest[1], False


def describe_many(repos, workers=8):
    """details() for several repos at once; a repo that fails gives None."""
    def one(repo):
        try:
            return details(repo)
        except HFError:
            return None
    with ThreadPoolExecutor(max(1, min(workers, len(repos) or 1))) as pool:
        return list(pool.map(one, repos))


def human_size(n):
    return f"{n / GB:.1f} GB" if n >= GB / 10 else f"{n / 1024 ** 2:.0f} MB"
