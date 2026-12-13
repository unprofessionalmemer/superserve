"""Internet access for the agent: web_search and web_fetch.

Search uses free public APIs that need no account: Stack Overflow (the Stack
Exchange API), MDN, Wikipedia and DuckDuckGo's Instant Answer API, asked at
the same time and merged. For full web search, point the `search_url`
setting at a SearXNG instance (e.g. one you run yourself), or set a Brave
Search API key in the BRAVE_API_KEY environment variable.

Pages are read as plain text (scripts, styles and navigation dropped), in
pieces that fit the model's context window.
"""
import gzip
import html
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser

from . import __version__

USER_AGENT = f"SuperServe/{__version__} (local AI coding assistant)"
TIMEOUT = 20
MAX_DOWNLOAD = 3 * 1024 * 1024   # bytes read from one page
PAGE_CHARS = 6000                # text returned per web_fetch call
MAX_RESULTS = 8


class WebError(Exception):
    pass


def _get(url, headers=None, data=None):
    """GET (or POST with data) a URL; returns (bytes, content_type, final_url)."""
    req = urllib.request.Request(url, data=data, headers={
        "User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate",
        "Accept": "text/html,application/json,text/plain;q=0.9,*/*;q=0.5",
        **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            body = resp.read(MAX_DOWNLOAD + 1)
            kind = resp.headers.get("Content-Type", "")
            encoding = (resp.headers.get("Content-Encoding") or "").lower()
            final = resp.geturl()
    except urllib.error.HTTPError as e:
        raise WebError(f"{url} answered {e.code} {e.reason}") from e
    except (urllib.error.URLError, OSError) as e:
        reason = getattr(e, "reason", e)
        raise WebError(f"couldn't reach {url} ({reason})") from e
    if encoding == "gzip":
        body = gzip.decompress(body)
    elif encoding == "deflate":
        body = zlib.decompress(body)
    return body, kind, final


def _get_json(url, headers=None):
    body, _, _ = _get(url, {"Accept": "application/json", **(headers or {})})
    return json.loads(body.decode("utf-8", errors="replace"))


def _decode(body, kind):
    m = re.search(r"charset=([\w-]+)", kind or "")
    charset = m.group(1) if m else None
    if not charset:
        m = re.search(rb"<meta[^>]+charset=[\"']?([\w-]+)", body[:4000], re.I)
        charset = m.group(1).decode() if m else "utf-8"
    try:
        return body.decode(charset, errors="replace")
    except LookupError:
        return body.decode("utf-8", errors="replace")


def _strip_tags(text):
    return html.unescape(re.sub(r"<[^>]+>", "", text or "")).strip()


# -- search ------------------------------------------------------------------

def _stackoverflow(query):
    q = urllib.parse.urlencode({"q": query, "site": "stackoverflow", "order": "desc",
                                "sort": "relevance", "pagesize": 4})
    data = _get_json(f"https://api.stackexchange.com/2.3/search/advanced?{q}")
    out = []
    for item in data.get("items", []):
        answered = "answered" if item.get("is_answered") else "no accepted answer"
        out.append({"title": _strip_tags(item.get("title")), "url": item.get("link"),
                    "snippet": f"Stack Overflow question, score {item.get('score', 0)}, "
                               f"{item.get('answer_count', 0)} answers ({answered})"})
    return out


def _mdn(query):
    q = urllib.parse.urlencode({"q": query, "locale": "en-US", "size": 4})
    data = _get_json(f"https://developer.mozilla.org/api/v1/search?{q}")
    return [{"title": d.get("title", ""), "url": "https://developer.mozilla.org" + d.get("mdn_url", ""),
             "snippet": "MDN: " + (d.get("summary") or "")}
            for d in data.get("documents", [])]


def _wikipedia(query):
    q = urllib.parse.urlencode({"action": "query", "list": "search", "srsearch": query,
                                "format": "json", "srlimit": 3})
    data = _get_json(f"https://en.wikipedia.org/w/api.php?{q}")
    out = []
    for item in (data.get("query") or {}).get("search", []):
        title = item.get("title", "")
        out.append({"title": title,
                    "url": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")),
                    "snippet": "Wikipedia: " + _strip_tags(item.get("snippet"))})
    return out


def _duckduckgo_answer(query):
    q = urllib.parse.urlencode({"q": query, "format": "json", "no_html": 1, "skip_disambig": 1})
    data = _get_json(f"https://api.duckduckgo.com/?{q}")
    out = []
    if data.get("AbstractText") and data.get("AbstractURL"):
        out.append({"title": data.get("Heading") or query, "url": data["AbstractURL"],
                    "snippet": data["AbstractText"]})
    for topic in data.get("RelatedTopics", [])[:3]:
        if topic.get("FirstURL") and topic.get("Text"):
            out.append({"title": topic["Text"].split(" - ")[0][:80], "url": topic["FirstURL"],
                        "snippet": topic["Text"]})
    return out


def _searxng(base, query):
    q = urllib.parse.urlencode({"q": query, "format": "json"})
    data = _get_json(f"{base.rstrip('/')}/search?{q}")
    return [{"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("content", "")}
            for r in data.get("results", [])]


def _brave(key, query):
    q = urllib.parse.urlencode({"q": query, "count": MAX_RESULTS})
    data = _get_json(f"https://api.search.brave.com/res/v1/web/search?{q}",
                     {"X-Subscription-Token": key})
    return [{"title": r.get("title", ""), "url": r.get("url", ""),
             "snippet": _strip_tags(r.get("description"))}
            for r in (data.get("web") or {}).get("results", [])]


def search(query, search_url=None, brave_key=None):
    """Results [{title, url, snippet}] for a query, from the configured
    full-web search, or else from the free public APIs at once."""
    query = " ".join(str(query or "").split())
    if not query:
        raise WebError("the search query is empty")
    if search_url:
        return _searxng(search_url, query)[:MAX_RESULTS]
    if brave_key:
        return _brave(brave_key, query)[:MAX_RESULTS]
    sources = [_stackoverflow, _mdn, _wikipedia, _duckduckgo_answer]
    with ThreadPoolExecutor(len(sources)) as pool:
        futures = [pool.submit(f, query) for f in sources]
    results, errors = [], []
    for f in futures:
        try:
            results.append(f.result())
        except Exception as e:  # one source failing shouldn't stop the others
            errors.append(str(e))
    merged, seen = [], set()
    # Interleave so each source gets a say: SO, MDN, Wikipedia, DDG, SO, ...
    for i in range(max((len(r) for r in results), default=0)):
        for r in results:
            if i < len(r) and r[i]["url"] and r[i]["url"] not in seen:
                seen.add(r[i]["url"])
                merged.append(r[i])
    if not merged and errors and len(errors) == len(sources):
        raise WebError("no search source could be reached: " + "; ".join(errors[:2]))
    return merged[:MAX_RESULTS]


def search_text(args, search_url=None, brave_key=None):
    """web_search's output for the model."""
    query = args.get("query", "")
    try:
        results = search(query, search_url, brave_key)
    except WebError as e:
        return f"Error: {e}"
    if not results:
        return (f"No results for {query!r}. Try other words, or read a page you know "
                "the address of with web_fetch.")
    lines = [f"Results for {query!r}:"]
    for n, r in enumerate(results, 1):
        snippet = " ".join(r["snippet"].split())[:240]
        lines.append(f"{n}. {r['title']}\n   {r['url']}\n   {snippet}")
    lines.append("Read a result with web_fetch (its url).")
    return "\n".join(lines)


# -- reading pages -----------------------------------------------------------

class _TextExtractor(HTMLParser):
    """The readable text of an HTML page, plus its title and links."""

    SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "iframe", "template",
            "button", "form", "select", "head"}
    BLOCK = {"p", "div", "section", "article", "main", "header", "li", "ul", "ol", "table",
             "tr", "br", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "blockquote", "dd", "dt",
             "hr", "figure", "figcaption"}

    def __init__(self, base):
        super().__init__(convert_charrefs=True)
        self.base = base
        self.parts, self.links = [], []
        self.title = ""
        self._skip = 0
        self._in_title = False
        self._pre = 0
        self._href = None
        self._link_text = []

    def handle_starttag(self, tag, attrs):
        if tag == "title" and not self.title:
            self._in_title = True  # the page's own title, not an icon's
        if tag in self.SKIP:
            self._skip += 1
            return
        if self._skip:
            return
        if tag in self.BLOCK and tag != "li":
            self.parts.append("\n")
        if tag in ("h1", "h2", "h3", "h4"):
            self.parts.append("#" * int(tag[1]) + " ")
        if tag == "li":
            self.parts.append("\n- ")
        if tag == "pre":
            self._pre += 1
            self.parts.append("\n```\n")
        if tag in ("td", "th"):
            self.parts.append(" | ")
        if tag == "a":
            href = dict(attrs).get("href")
            if href and not href.startswith(("#", "javascript:", "mailto:")):
                self._href = urllib.parse.urljoin(self.base, href)
                self._link_text = []

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        if tag in self.SKIP:
            self._skip = max(0, self._skip - 1)
            return
        if self._skip:
            return
        if tag == "pre":
            self._pre = max(0, self._pre - 1)
            self.parts.append("\n```\n")
        elif tag in self.BLOCK and tag not in ("li", "ul", "ol"):
            self.parts.append("\n")
        if tag == "a" and self._href:
            text = " ".join("".join(self._link_text).split())
            if text and len(self.links) < 400:
                self.links.append((text[:80], self._href))
            self._href = None

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        if self._skip:
            return
        if self._href is not None:
            self._link_text.append(data)
        self.parts.append(data if self._pre else re.sub(r"\s+", " ", data))

    def text(self):
        raw = "".join(self.parts)
        out, blank, in_code = [], 0, False
        for ln in raw.split("\n"):
            if ln.strip() == "```":
                in_code = not in_code
                out.append("```")
                blank = 0
                continue
            if in_code:  # code keeps its layout
                out.append(ln.rstrip())
                continue
            if ln.strip():
                out.append(re.sub(r"^- +", "- ", ln.strip()))
                blank = 0
            elif blank == 0 and out:
                out.append("")
                blank = 1
        text = "\n".join(out).strip()
        return re.sub(r"```\n\n+", "```\n", text)


_SO_QUESTION = re.compile(r"https?://(?:www\.)?stackoverflow\.com/(?:questions|q)/(\d+)")


def _stackoverflow_page(qid):
    """A Stack Overflow question and its best answers, through the API."""
    filt = "withbody"
    q = _get_json(f"https://api.stackexchange.com/2.3/questions/{qid}?site=stackoverflow&filter={filt}")
    a = _get_json(f"https://api.stackexchange.com/2.3/questions/{qid}/answers?site=stackoverflow"
                  f"&order=desc&sort=votes&pagesize=3&filter={filt}")
    items = q.get("items") or []
    if not items:
        raise WebError(f"Stack Overflow question {qid} wasn't found")
    question = items[0]
    parts = [f"# {_strip_tags(question.get('title'))}", "", _html_to_text(question.get("body", ""))]
    for ans in a.get("items", []):
        mark = " (accepted)" if ans.get("is_accepted") else ""
        parts += ["", f"## Answer, score {ans.get('score', 0)}{mark}", "",
                  _html_to_text(ans.get("body", ""))]
    return _strip_tags(question.get("title")), "\n".join(parts), []


def _html_to_text(markup, base=""):
    parser = _TextExtractor(base)
    parser.feed(markup)
    parser.close()
    return parser.text()


def read_page(url):
    """(title, text, links) of a web page."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise WebError(f"{url!r} isn't a web address (it needs to start with http:// or https://)")
    m = _SO_QUESTION.match(url)
    if m:
        return _stackoverflow_page(m.group(1))
    body, kind, final = _get(url)
    kind = kind.lower()
    if len(body) > MAX_DOWNLOAD:
        body = body[:MAX_DOWNLOAD]
    if "pdf" in kind or body[:5] == b"%PDF-":
        raise WebError("that's a PDF, which web_fetch can't read")
    if kind and not any(t in kind for t in ("html", "text", "json", "xml", "javascript")):
        raise WebError(f"that's {kind.split(';')[0]}, not a page web_fetch can read")
    text = _decode(body, kind)
    if "html" in kind or re.match(r"\s*(<!doctype html|<html)", text[:200], re.I):
        parser = _TextExtractor(final)
        parser.feed(text)
        parser.close()
        return " ".join(parser.title.split()), parser.text(), parser.links
    if "json" in kind:
        try:
            text = json.dumps(json.loads(text), indent=2)
        except ValueError:
            pass
    return "", text, []


def fetch_text(args):
    """web_fetch's output for the model: a piece of the page's text."""
    url = str(args.get("url", "")).strip()
    try:
        offset = max(int(args.get("offset") or 0), 0)
    except (TypeError, ValueError):
        offset = 0
    try:
        title, text, links = read_page(url)
    except WebError as e:
        return f"Error: {e}"
    except Exception as e:  # malformed pages, odd encodings
        return f"Error: couldn't read {url} ({e})"
    if not text.strip():
        return f"{url} has no readable text (it may need JavaScript to show its content)."
    piece = text[offset:offset + PAGE_CHARS]
    head = f"{title}\n{url}\n" if title else f"{url}\n"
    out = head + (f"(from character {offset})\n" if offset else "") + "\n" + piece
    rest = len(text) - (offset + len(piece))
    if rest > 0:
        out += (f"\n\n(… {rest} more characters: call web_fetch with offset="
                f"{offset + len(piece)} to read on)")
    elif links and offset == 0:
        wanted = [(t, u) for t, u in links if urllib.parse.urlparse(u).netloc][:15]
        if wanted:
            out += "\n\nLinks on the page:\n" + "\n".join(f"- {t}: {u}" for t, u in wanted)
    return out
