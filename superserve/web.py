"""Internet access for the agent: web_search and web_fetch.

Search uses free public APIs that need no account: Stack Overflow (the Stack
Exchange API), MDN, Wikipedia and DuckDuckGo's Instant Answer API, asked at
the same time and merged. For full web search, point the `search_url`
setting at a SearXNG instance (e.g. one you run yourself), or set a Brave
Search API key in the BRAVE_API_KEY environment variable.

Pages are read as plain text (scripts, styles and navigation dropped), in
pieces that fit the model's context window.
"""
import html
import json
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
            kind = resp.headers.get("Content-Type", "")
            encoding = (resp.headers.get("Content-Encoding") or "").lower()
            final = resp.geturl()
            body = _read_body(resp, encoding)
    except urllib.error.HTTPError as e:
        raise WebError(f"{url} answered {e.code} {e.reason}") from e
    except (urllib.error.URLError, OSError) as e:
        reason = getattr(e, "reason", e)
        raise WebError(f"couldn't reach {url} ({reason})") from e
    return body, kind, final


def _read_body(resp, encoding):
    """Up to MAX_DOWNLOAD (+1, to tell it was cut) bytes of the page, unpacked
    as it arrives when compressed: a big compressed page is cut short like any
    other, rather than failing because its end was never read."""
    if encoding not in ("gzip", "deflate"):
        return resp.read(MAX_DOWNLOAD + 1)
    unpack = zlib.decompressobj(zlib.MAX_WBITS | 32)  # gzip or zlib header
    out, first = bytearray(), True
    try:
        while len(out) <= MAX_DOWNLOAD:
            chunk = resp.read(64 * 1024)
            if not chunk:
                out += unpack.flush()
                break
            try:
                out += unpack.decompress(chunk, MAX_DOWNLOAD + 1 - len(out))
            except zlib.error:
                if not (first and encoding == "deflate"):
                    raise
                unpack = zlib.decompressobj(-zlib.MAX_WBITS)  # deflate without a header
                out += unpack.decompress(chunk, MAX_DOWNLOAD + 1 - len(out))
            first = False
    except zlib.error as e:
        raise WebError(f"couldn't unpack the page ({e})") from e
    return bytes(out[:MAX_DOWNLOAD + 1])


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


_WEATHER = re.compile(r"\b(weather|forecast|temperature|rain(ing)?|snow(ing)?|sunny|"
                      r"how (hot|cold|warm)|humidity|wind)\b", re.I)
_WEATHER_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog",
    48: "freezing fog", 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
    56: "freezing drizzle", 57: "freezing drizzle", 61: "light rain", 63: "rain",
    65: "heavy rain", 66: "freezing rain", 67: "freezing rain", 71: "light snow",
    73: "snow", 75: "heavy snow", 77: "snow grains", 80: "rain showers", 81: "rain showers",
    82: "violent rain showers", 85: "snow showers", 86: "heavy snow showers",
    95: "thunderstorm", 96: "thunderstorm with hail", 99: "thunderstorm with heavy hail",
}


_NOT_PLACES = re.compile(r"\b(api|apis|app|apps|data|service|services|website|site|code|json|"
                         r"python|javascript|js|library|package|free|key|online|current|"
                         r"live|real[- ]time|report|update|today|now)\b", re.I)


def _weather_place(query):
    """"current weather in frankfurt, germany" -> ("frankfurt", "germany").
    Only a place named after in/for/at/near counts, so "current weather API"
    doesn't become Apia, Samoa."""
    m = re.search(r"\b(?:in|for|at|near)\s+(.+)$", query, re.I)
    if not m:
        return ("", "")
    place = m.group(1)
    place = re.sub(r"\b(today|tonight|tomorrow|now|right now|currently|current|this week|"
                   r"weather|forecast|the|like|is|what's|what is|\?)\b", " ", place, flags=re.I)
    place = re.sub(r"[?!.]", " ", place)
    parts = [" ".join(p.split()) for p in place.split(",") if p.strip()]
    if not parts or _NOT_PLACES.search(parts[0]) and not _NOT_PLACES.sub("", parts[0]).strip():
        return ("", "")
    return (parts[0], parts[-1] if len(parts) > 1 else "")


def weather_query(query, user_text):
    """A weather search without a place ("current weather API") gets the
    place from the user's question ("what's the weather in paris")."""
    query = str(query or "")
    if not _WEATHER.search(query) or _weather_place(query)[0]:
        return query
    city, region = _weather_place(str(user_text or ""))
    if not city or not _WEATHER.search(str(user_text or "")):
        return query
    return f"{query} in {city}" + (f", {region}" if region else "")


def _weather(query):
    """Current weather and a 3-day forecast from Open-Meteo (free, no key)."""
    if not _WEATHER.search(query):
        return []
    city, region = _weather_place(query)
    if not city:
        return []
    q = urllib.parse.urlencode({"name": city, "count": 5, "language": "en", "format": "json"})
    places = _get_json(f"https://geocoding-api.open-meteo.com/v1/search?{q}").get("results") or []
    if region:
        wanted = region.lower()
        places.sort(key=lambda p: not any(wanted in str(p.get(k, "")).lower()
                                          for k in ("country", "admin1", "country_code")))
    if not places:
        return []
    p = places[0]
    q = urllib.parse.urlencode({
        "latitude": p["latitude"], "longitude": p["longitude"], "timezone": "auto",
        "forecast_days": 3,
        "current": "temperature_2m,apparent_temperature,relative_humidity_2m,precipitation,"
                   "weather_code,wind_speed_10m",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,"
                 "precipitation_probability_max"})
    data = _get_json(f"https://api.open-meteo.com/v1/forecast?{q}")
    cur, day = data.get("current") or {}, data.get("daily") or {}
    name = ", ".join(x for x in (p.get("name"), p.get("admin1"), p.get("country")) if x)
    text = (f"Now ({cur.get('time', '').replace('T', ' ')} local time): "
            f"{_WEATHER_CODES.get(cur.get('weather_code'), 'unknown')}, "
            f"{cur.get('temperature_2m')}°C (feels like {cur.get('apparent_temperature')}°C), "
            f"humidity {cur.get('relative_humidity_2m')}%, wind {cur.get('wind_speed_10m')} km/h, "
            f"precipitation {cur.get('precipitation')} mm.")
    for i, date in enumerate(day.get("time", [])[:3]):
        text += (f" {date}: {_WEATHER_CODES.get(day['weather_code'][i], '?')}, "
                 f"{day['temperature_2m_min'][i]}–{day['temperature_2m_max'][i]}°C, "
                 f"{day['precipitation_probability_max'][i]}% chance of rain.")
    return [{"title": f"Weather in {name} (Open-Meteo)",
             "url": f"https://open-meteo.com/en/docs#latitude={p['latitude']}&longitude={p['longitude']}",
             "snippet": text, "full": True}]


_STOPWORDS = set("""the a an in on at for of to and or is are was what's what how do does
with from by it this that my your me i you can get using use""".split())


def _relevance(result, words):
    """Share of the query's words found in a result's title and snippet."""
    if not words:
        return 1.0
    text = (result["title"] + " " + result["snippet"]).lower()
    # Word stems, so "germany" matches "German" and "arrays" matches "array".
    return sum(1 for w in words if w[:max(4, len(w) - 2)] in text) / len(words)


SEARXNG_JSON_HELP = ("SearXNG answers 403 when JSON results are turned off, which is "
                     "its default. In the server's settings.yml, add json under "
                     "search: formats (formats: [html, json]) and restart it.")


def _searxng(base, query):
    q = urllib.parse.urlencode({"q": query, "format": "json"})
    url = f"{base.rstrip('/')}/search?{q}"
    try:
        data = _get_json(url)
    except WebError as e:
        if " answered 403 " in str(e):
            raise WebError(f"the SearXNG server {base} refused JSON results (403). "
                           + SEARXNG_JSON_HELP) from e
        if " answered 429 " in str(e):
            raise WebError(f"the SearXNG server {base} is limiting requests (429): its "
                           "limiter (bot detection) blocks SuperServe. Turn off "
                           "server: limiter in its settings.yml, or allow your address "
                           "in its limiter.toml") from e
        raise
    except ValueError as e:  # an HTML page instead of JSON
        raise WebError(f"the SearXNG server {base} didn't answer with JSON. "
                       + SEARXNG_JSON_HELP) from e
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
    sources = [_weather, _stackoverflow, _mdn, _wikipedia, _duckduckgo_answer]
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
    tried = len(sources) - (0 if _WEATHER.search(query) else 1)  # weather only runs for weather
    if not merged and errors and len(errors) >= tried:
        raise WebError("no search source could be reached: " + "; ".join(errors[:2]))
    # Best matches first; ones sharing hardly any words with the query go last.
    words = [w for w in re.findall(r"[a-z0-9][a-z0-9+#.-]*", query.lower())
             if w not in _STOPWORDS and len(w) > 1]
    order = {id(r): i for i, r in enumerate(merged)}
    score = {id(r): round(_relevance(r, words), 1) for r in merged}
    merged.sort(key=lambda r: (-(r.get("full") is True), -score[id(r)], order[id(r)]))
    good = [r for r in merged if score[id(r)] >= 0.3 or r.get("full")]
    if len(good) >= 3:
        merged = good  # enough real matches: drop the ones that only share a word
    return merged[:MAX_RESULTS]


FREE_SOURCES_NOTE = ("(Searched Stack Overflow, MDN, Wikipedia, DuckDuckGo instant answers and "
                     "Open-Meteo weather. These have documentation, programming answers, "
                     "encyclopedia articles and weather, but no news, prices or other live "
                     "information; full web search isn't set up. If the answer isn't here, "
                     "say so plainly.)")


def search_text(args, search_url=None, brave_key=None):
    """web_search's output for the model."""
    query = args.get("query", "")
    problem = None
    try:
        results = search(query, search_url, brave_key)
    except WebError as e:
        if not search_url:
            return f"Error: {e}"
        # The SearXNG server failed: search the other way instead of not at all.
        problem = (f"(The full web search failed, so the free sources were used: {e} "
                   "Tell the user this once.)")
        search_url = None
        try:
            results = search(query, None, brave_key)
        except WebError as e2:
            return f"Error: {e2}\n{problem}"
    if not results:
        return (f"No results for {query!r}. Try other words, or read a page you know "
                "the address of with web_fetch."
                + ("\n" + FREE_SOURCES_NOTE if not search_url and not brave_key else "")
                + ("\n" + problem if problem else ""))
    lines = [f"Results for {query!r}:"]
    for n, r in enumerate(results, 1):
        snippet = " ".join(r["snippet"].split())
        snippet = snippet if r.get("full") else snippet[:240]
        lines.append(f"{n}. {r['title']}\n   {r['url']}\n   {snippet}")
    if results and results[0].get("full"):
        lines.append("Result 1 has the data itself: answer from it now.")
    else:
        lines.append("Read a result with web_fetch (its url).")
    if not search_url and not brave_key:
        lines.append(FREE_SOURCES_NOTE)
    if problem:
        lines.append(problem)
    return "\n".join(lines)


def check_searxng(base):
    """(ok, detail) for a SearXNG server: does it answer a search with JSON?"""
    try:
        results = _searxng(base, "python")
    except WebError as e:
        return False, str(e)
    return True, f"{base} ({len(results)} results for a test search)"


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
        self._skip_head = 0  # how much of _skip is <head> (where the real title is)
        self._in_title = False
        self._pre = 0
        self._href = None
        self._link_text = []

    def handle_starttag(self, tag, attrs):
        if tag == "title" and not self.title and self._skip == self._skip_head:
            self._in_title = True  # the page's own title, not an icon's (<svg><title>)
        if tag in self.SKIP:
            self._skip += 1
            self._skip_head += tag == "head"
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
            if tag == "head":
                self._skip_head = max(0, self._skip_head - 1)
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
