"""Internet access: search, reading pages, and asking before unknown pages.
No real network: the HTTP layer is replaced with canned answers."""
import io
import json
from unittest import mock

import pytest

from superserve import chat, tools, web


PAGE = b"""<!doctype html><html><head><title>Array map - MDN</title>
<style>body{}</style><script>var x=1</script></head><body>
<nav><a href="/home">Home</a></nav>
<svg><title>icon</title></svg>
<h1>Array.prototype.map()</h1>
<p>The <code>map()</code> method creates a new array.</p>
<ul><li>one</li><li>two</li></ul>
<pre>const a = [1, 2];
  a.map(x =&gt; x * 2);</pre>
<p>See <a href="/en-US/docs/forEach">forEach</a>.</p>
<footer>cookie banner</footer></body></html>"""


def fake_get(routes):
    def get(url, headers=None, data=None):
        for key, (body, kind) in routes.items():
            if key in url:
                return (body if isinstance(body, bytes) else json.dumps(body).encode()), kind, url
        raise web.WebError(f"couldn't reach {url} (offline)")
    return get


def test_page_is_read_as_clean_text():
    with mock.patch.object(web, "_get", fake_get({"mdn": (PAGE, "text/html; charset=utf-8")})):
        out = web.fetch_text({"url": "https://mdn.example/map"})
    assert out.startswith("Array map - MDN\nhttps://mdn.example/map")
    assert "# Array.prototype.map()" in out and "- one\n- two" in out
    assert "  a.map(x => x * 2);" in out  # code keeps its layout
    for gone in ("var x", "body{}", "cookie banner", "icon", "Home"):
        assert gone not in out
    assert "forEach: https://mdn.example/en-US/docs/forEach" in out  # links listed


def test_long_pages_come_in_pieces():
    long = b"<html><body><p>" + b"word " * 2000 + b"</p></body></html>"
    with mock.patch.object(web, "_get", fake_get({"long": (long, "text/html")})):
        first = web.fetch_text({"url": "https://long.example"})
        assert "call web_fetch with offset=6000" in first
        second = web.fetch_text({"url": "https://long.example", "offset": 6000})
    assert "(from character 6000)" in second and "more characters" not in second


@pytest.mark.parametrize("url,expected", [
    ("file:///etc/passwd", "isn't a web address"),
    ("ftp://x.org/a", "isn't a web address"),
])
def test_only_web_addresses(url, expected):
    assert expected in web.fetch_text({"url": url})


def test_pdf_and_binary_are_refused():
    with mock.patch.object(web, "_get", fake_get({"pdf": (b"%PDF-1.4 ...", "application/pdf"),
                                                  "zip": (b"PK..", "application/zip")})):
        assert "PDF" in web.fetch_text({"url": "https://x.example/a.pdf"})
        assert "application/zip" in web.fetch_text({"url": "https://x.example/a.zip"})


def test_search_merges_the_free_sources_and_survives_failures():
    routes = {
        "api.stackexchange.com": ({"items": [{"title": "How to map &amp; filter", "link": "https://stackoverflow.com/q/1",
                                              "score": 5, "answer_count": 2, "is_answered": True}]}, "application/json"),
        "developer.mozilla.org/api": ({"documents": [{"title": "Array.map", "mdn_url": "/en-US/docs/map",
                                                       "summary": "Creates a new array."}]}, "application/json"),
        # Wikipedia and DuckDuckGo are "offline" here
    }
    with mock.patch.object(web, "_get", fake_get(routes)):
        out = web.search_text({"query": "js map"})
    assert "1. How to map & filter\n   https://stackoverflow.com/q/1" in out
    assert "2. Array.map\n   https://developer.mozilla.org/en-US/docs/map" in out
    with mock.patch.object(web, "_get", fake_get({})):
        assert web.search_text({"query": "js map"}).startswith("Error: no search source")


def test_searxng_is_used_when_configured():
    routes = {"localhost:8888/search": ({"results": [{"title": "T", "url": "https://t.example",
                                                      "content": "c"}]}, "application/json")}
    with mock.patch.object(web, "_get", fake_get(routes)):
        out = web.search_text({"query": "x"}, search_url="http://localhost:8888")
    assert "1. T\n   https://t.example\n   c" in out


def test_stackoverflow_questions_are_read_through_the_api():
    routes = {
        "/answers?": ({"items": [{"body": "<p>Use <code>some()</code>.</p>", "score": 9,
                                  "is_accepted": True}]}, "application/json"),
        "questions/42?": ({"items": [{"title": "Break in map?", "body": "<p>How?</p>"}]},
                          "application/json"),
    }
    with mock.patch.object(web, "_get", fake_get(routes)):
        out = web.fetch_text({"url": "https://stackoverflow.com/questions/42/break-in-map"})
    assert "# Break in map?" in out and "## Answer, score 9 (accepted)" in out
    assert "Use some()." in out


def test_web_tools_are_offered_unless_turned_off():
    names = {d["function"]["name"] for d in tools.get_tool_definitions(web=True)}
    assert {"web_search", "web_fetch"} <= names
    names = {d["function"]["name"] for d in tools.get_tool_definitions(web=False)}
    assert "web_search" not in names
    assert tools.canonical("google", {"q": "x"}) == ("web_search", {"query": "x"})
    assert tools.canonical("browse", {"link": "u"}) == ("web_fetch", {"url": "u"})


def _sse(name, args):
    body = ("data: " + json.dumps({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c",
            "function": {"name": name, "arguments": json.dumps(args)}}]}}]}) + "\n\ndata: [DONE]\n\n")
    return io.BytesIO(body.encode())


def _text(t):
    return io.BytesIO(("data: " + json.dumps({"choices": [{"delta": {"content": t}}]})
                       + "\n\ndata: [DONE]\n\n").encode())


@pytest.mark.parametrize("known", [True, False])
def test_unknown_pages_need_approval(known):
    url = "https://docs.example/page"
    history = [{"role": "user", "content": f"read {url}" if known else "read the docs"}]
    replies = [_sse("web_fetch", {"url": url}), _text("ok")]
    asked = []
    with mock.patch.object(chat, "_open", lambda u, p: replies.pop(0)), \
         mock.patch.object(web, "fetch_text", lambda a: "page text"):
        chat.agent_turn("http://h", "m", history,
                        confirm=lambda n, a: asked.append(n) or n != "open_url")
    tool_out = [m["content"] for m in history if m["role"] == "tool"][0]
    if known:
        assert asked == ["web_fetch"] and tool_out == "page text"
    else:
        assert asked == ["open_url"] and tool_out == chat.DECLINED_MESSAGE


def test_ask_first_covers_unknown_pages():
    confirm = chat.make_confirm(auto_approve=False, interactive=False)
    assert confirm("web_search", {"query": "x"}) and confirm("web_fetch", {"url": "u"})
    assert not confirm("open_url", {"url": "u"})


def test_thinking_prompt():
    assert "<think>" in chat.build_system(home="/h", cwd="/h", think=True)
    assert "<think>" not in chat.build_system(home="/h", cwd="/h")


GEO = {"results": [
    {"name": "Frankfurt (Oder)", "admin1": "Brandenburg", "country": "Germany", "latitude": 52.3, "longitude": 14.5},
    {"name": "Frankfort", "admin1": "Kentucky", "country": "United States", "latitude": 38.2, "longitude": -84.9},
]}
FORECAST = {"current": {"time": "2026-12-13T08:30", "temperature_2m": 3.8, "apparent_temperature": 0.1,
                        "relative_humidity_2m": 93, "precipitation": 0.2, "weather_code": 61,
                        "wind_speed_10m": 15.0},
            "daily": {"time": ["2026-12-13"], "weather_code": [80], "temperature_2m_min": [3.1],
                      "temperature_2m_max": [8.4], "precipitation_probability_max": [100]}}


@pytest.mark.parametrize("query,place", [
    ("current weather in frankfurt, germany", ("frankfurt", "germany")),
    ("what's the weather in Paris today?", ("Paris", "")),
    ("forecast for Austin, Texas", ("Austin", "Texas")),
])
def test_weather_place(query, place):
    assert web._weather_place(query) == place


def test_weather_comes_first_with_real_numbers():
    geo = {"results": list(reversed(GEO["results"]))}  # the US one first: the country decides
    routes = {"geocoding-api.open-meteo.com": (geo, "application/json"),
              "api.open-meteo.com/v1/forecast": (FORECAST, "application/json"),
              "en.wikipedia.org": ({"query": {"search": [{"title": "Frankfurt", "snippet": "a German city"}]}},
                                   "application/json")}
    with mock.patch.object(web, "_get", fake_get(routes)):
        out = web.search_text({"query": "current weather in frankfurt, germany"})
    first = out.split("\n2.")[0]
    assert "Weather in Frankfurt (Oder), Brandenburg, Germany (Open-Meteo)" in first
    assert "light rain, 3.8°C (feels like 0.1°C), humidity 93%" in first
    assert "2026-12-13: rain showers, 3.1–8.4°C, 100% chance of rain" in first
    assert "no news, prices or other live information" in out


def test_results_that_only_share_a_word_drop_out():
    routes = {"developer.mozilla.org/api": ({"documents": [
                  {"title": "current", "mdn_url": "/x", "summary": "XPath function"},
                  {"title": "Array map", "mdn_url": "/a", "summary": "javascript array map"}]}, "application/json"),
              "en.wikipedia.org": ({"query": {"search": [
                  {"title": "JavaScript arrays", "snippet": "map and filter"},
                  {"title": "Map (JavaScript)", "snippet": "array map method"}]}}, "application/json")}
    with mock.patch.object(web, "_get", fake_get(routes)):
        titles = [r["title"] for r in web.search("current javascript array map")]
    assert titles[-1] != "current" or len(titles) < 4
    assert "current" not in titles


PARIS = ("To provide the weather information in Paris, I need to search the internet for "
         "the latest data. Let's do that.\n\n<web_search query=\"current weather in Paris\">")


def test_a_search_written_as_a_tag_runs():
    replies = [_text(PARIS), _text("It's 7°C and cloudy in Paris.")]
    history = [{"role": "user", "content": "what's the weather in paris"}]
    with mock.patch.object(chat, "_open", lambda u, p: replies.pop(0)), \
         mock.patch.object(web, "search_text", lambda a, *r: f"results for {a['query']}"):
        reply = chat.agent_turn("http://h", "m", history, confirm=lambda n, a: True)
    assert reply == "It's 7°C and cloudy in Paris."
    call = [m for m in history if m.get("tool_calls")][0]
    assert call["tool_calls"][0]["function"]["name"] == "web_search"
    assert [m for m in history if m["role"] == "tool"][0]["content"] == \
        "results for current weather in Paris"


@pytest.mark.parametrize("text,calls", [
    ("<bash>ls -la</bash>", [("bash", {"command": "ls -la"})]),
    ('<web_fetch url="https://x.org"/>', [("web_fetch", {"url": "https://x.org"})]),
    ('<search>python 3.13 release</search>', [("web_search", {"query": "python 3.13 release"})]),
    ('<read path="a.py"></read>', [("read", {"path": "a.py"})]),
    ('```html\n<read path="x">\n```', []),
    ('<div class="a">hi</div> <web_search>', []),
])
def test_tag_tool_calls(text, calls):
    found, _ = chat._tag_tool_calls(text)
    assert [(n, json.loads(a)) for n, a in found] == calls


def test_an_announced_lookup_that_stops_is_carried_on():
    history = [{"role": "user", "content": "what's the weather in paris"}]
    msg = chat._unfinished_change("I need to search the internet for that. Let's do that.", history)
    assert "web_search" in msg and "didn't call the tool" in msg
    assert chat._unfinished_change("It's sunny in Paris.", history) is None


@pytest.mark.parametrize("query,user,expected", [
    ("current weather API", "what's the weather in paris", "current weather API in paris"),
    ("weather in Lyon", "what's the weather in paris", "weather in Lyon"),
    ("current weather API", "how do I call a weather API?", "current weather API"),
    ("javascript map", "what's the weather in paris", "javascript map"),
])
def test_weather_search_takes_the_place_from_the_question(query, user, expected):
    assert web.weather_query(query, user) == expected
    assert web._weather_place("current weather API") == ("", "")


def test_search_without_a_place_uses_the_users_place():
    replies = [_sse("web_search", {"query": "current weather API"}), _text("Rainy, 7°C.")]
    history = [{"role": "user", "content": "what's the weather in paris"}]
    seen = []
    with mock.patch.object(chat, "_open", lambda u, p: replies.pop(0)), \
         mock.patch.object(web, "search_text", lambda a, *r: seen.append(a["query"]) or "results"):
        chat.agent_turn("http://h", "m", history, confirm=lambda n, a: True)
    assert seen == ["current weather API in paris"]


def test_a_made_up_api_key_isnt_run():
    cmd = "curl 'https://api.openweathermap.org/data/2.5/weather?q=Paris&appid=your_api_key'"
    replies = [_sse("bash", {"command": cmd}), _text("ok")]
    history = [{"role": "user", "content": "what's the weather in paris"}]
    asked = []
    with mock.patch.object(chat, "_open", lambda u, p: replies.pop(0)):
        chat.agent_turn("http://h", "m", history, confirm=lambda n, a: asked.append(n) or True)
    assert asked == []  # nothing to approve: it never runs
    out = [m["content"] for m in history if m["role"] == "tool"][0]
    assert "'your_api_key' is a placeholder" in out
    assert not chat._FAKE_KEY.search("curl wttr.in/paris")
    assert not chat._FAKE_KEY.search("curl -H \"Authorization: Bearer $API_KEY\" x")


def test_tool_output_written_into_a_reply_is_dropped_and_it_carries_on():
    fake = ("It seems there was an issue with the API key. Let's try using a different "
            "weather API or service.\n\n<tool_response>\nResults for 'current weather API':\n1. ...")
    replies = [_text(fake), _sse("web_search", {"query": "weather in paris"}), _text("Rainy, 7°C.")]
    history = [{"role": "user", "content": "what's the weather in paris"}]
    with mock.patch.object(chat, "_open", lambda u, p: replies.pop(0)), \
         mock.patch.object(web, "search_text", lambda a, *r: "results"):
        reply = chat.agent_turn("http://h", "m", history, confirm=lambda n, a: True,
                                nudge_edits=True)
    assert reply == "Rainy, 7°C."
    assert not any("<tool_response>" in str(m.get("content")) for m in history)


@pytest.mark.parametrize("reply", [
    "I don't have real-time weather information. You can check a weather app.",
    "I don't have real-time data, but you can find the latest Olympic results online.",
    "As an AI, I can't browse the internet.",
])
def test_claiming_no_internet_is_corrected(reply):
    msg = chat._unfinished_change(reply, [{"role": "user", "content": "what is the weather in paris"}])
    assert msg and "web_search" in msg


SEARCHED = [{"role": "user", "content": "what is the weather in paris"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c", "content": "Results..."}]


def test_offering_to_read_more_after_a_search_is_carried_on():
    offer = "I've found the current weather information for Paris. Would you like me to read more from the first result?"
    assert "Don't ask" in chat._unfinished_change(offer, SEARCHED)
    # the same offer in an ordinary coding chat is a real question
    assert chat._unfinished_change("Would you like me to check the other files?",
                                   [{"role": "user", "content": "fix the bug"}]) is None


def test_reading_announced_after_sure_is_carried_on():
    history = SEARCHED + [{"role": "assistant", "content": "Want more?"}, {"role": "user", "content": "sure"}]
    msg = chat._unfinished_change('Sure, I\'ll read more from the "Olympic Games" Wikipedia page.', history)
    assert "web_fetch" in msg


def test_the_prompt_knows_the_date():
    import datetime
    assert str(datetime.date.today().year) in chat.build_system(home="/h", cwd="/h")


def _think_only(reason, content=""):
    events = [{"choices": [{"delta": {"reasoning": reason}}]}]
    if content:
        events.append({"choices": [{"delta": {"content": content}}]})
    return io.BytesIO(("".join("data: " + json.dumps(e) + "\n\n" for e in events)
                       + "data: [DONE]\n\n").encode())


def test_an_empty_reply_after_thinking_is_asked_again():
    replies = [_think_only("I should fix the layout."), _text("Fixed the layout.")]
    history = [{"role": "user", "content": "the numbers are disorganized"}]
    with mock.patch.object(chat, "_open", lambda u, p: replies.pop(0)):
        reply = chat.agent_turn("http://h", "m", history, confirm=lambda n, a: True)
    assert reply == "Fixed the layout."
    assert any("Your last reply was empty" in str(m["content"]) for m in history)
    assert not any(m["role"] == "assistant" and m.get("content") == "" for m in history)


def test_it_gives_up_after_two_empty_replies():
    replies = [_think_only("hmm"), _think_only("hmm"), _think_only("hmm")]
    lines = []

    class Out:
        def __getattr__(self, name):
            return lambda *a, **k: None
        def line(self, t, style=None):
            lines.append(t)
    history = [{"role": "user", "content": "do it"}]
    with mock.patch.object(chat, "_open", lambda u, p: replies.pop(0)):
        assert chat.agent_turn("http://h", "m", history, out=Out(), confirm=lambda n, a: True) == ""
    assert "the model stopped without replying" in lines and not replies


def test_a_tool_call_left_in_the_thinking_is_used():
    thought = ('The 0 button spans two columns. I will edit it.\n<tool_call>\n'
               '{"name": "web_search", "arguments": {"query": "css grid calculator"}}\n</tool_call>')
    replies = [_think_only(thought), _text("done")]
    history = [{"role": "user", "content": "look it up"}]
    with mock.patch.object(chat, "_open", lambda u, p: replies.pop(0)), \
         mock.patch.object(web, "search_text", lambda a, *r: "results"):
        assert chat.agent_turn("http://h", "m", history, confirm=lambda n, a: True) == "done"
    call = [m for m in history if m.get("tool_calls")][0]["tool_calls"][0]["function"]
    assert call["name"] == "web_search" and json.loads(call["arguments"]) == {"query": "css grid calculator"}


def test_plans_in_thinking_are_not_run():
    assert chat._calls_in_reasoning('I could call {"name": "bash"} maybe, or edit the file.') == []


def _cut_off(text=""):
    events = [{"choices": [{"delta": {"content": text}}]},
              {"choices": [{"delta": {}, "finish_reason": "length"}]}]
    return io.BytesIO(("".join("data: " + json.dumps(e) + "\n\n" for e in events)
                       + "data: [DONE]\n\n").encode())


def test_a_full_context_window_makes_room_and_tries_again():
    page = "word " * 2000
    history = [{"role": "user", "content": "find the olympics results"},
               {"role": "assistant", "content": None, "tool_calls": [
                   {"id": "c", "type": "function", "function": {"name": "web_fetch", "arguments": "{}"}}]},
               {"role": "tool", "tool_call_id": "c", "content": page},
               {"role": "assistant", "content": "Norway won."},
               {"role": "user", "content": "now make a calculator"},
               {"role": "assistant", "content": "ok"},
               {"role": "user", "content": "add animations"}]
    replies = [_cut_off(), _text("Added animations.")]
    lines = []

    class Out:
        def __getattr__(self, name):
            return lambda *a, **k: None
        def line(self, t, style=None):
            lines.append(t)
    with mock.patch.object(chat, "_open", lambda u, p: replies.pop(0)):
        reply = chat.agent_turn("http://h", "m", history, out=Out(), confirm=lambda n, a: True)
    assert reply == "Added animations."
    assert len(history[2]["content"]) < 600 and "more characters left out" in history[2]["content"]
    assert any("filled the model's context window" in t and "trying again" in t for t in lines)


def test_nothing_to_shorten_says_to_start_a_new_chat():
    lines = []

    class Out:
        def __getattr__(self, name):
            return lambda *a, **k: None
        def line(self, t, style=None):
            lines.append(t)
    with mock.patch.object(chat, "_open", lambda u, p: _cut_off("Here is")):
        reply = chat.agent_turn("http://h", "m", [{"role": "user", "content": "hi"}], out=Out(),
                                confirm=lambda n, a: True)
    assert reply == "Here is" and any("Ctrl+L" in t for t in lines)


# -- SearXNG refusing JSON ----------------------------------------------------------
def _refuse(code):
    import urllib.error

    def fake(req, timeout=None):
        url = req.full_url
        if "sear.example" in url:
            raise urllib.error.HTTPError(url, code, "Forbidden", {}, None)
        raise web.WebError("offline")  # the free sources, in this test
    return fake


def test_searxng_403_says_how_to_turn_json_on():
    from unittest import mock
    with mock.patch.object(web.urllib.request, "urlopen", _refuse(403)):
        ok, detail = web.check_searxng("https://sear.example")
    assert not ok and "refused JSON results (403)" in detail and "formats" in detail


def test_searxng_429_points_at_the_limiter():
    from unittest import mock
    with mock.patch.object(web.urllib.request, "urlopen", _refuse(429)):
        ok, detail = web.check_searxng("https://sear.example")
    assert not ok and "limiter" in detail


def test_a_failing_searxng_falls_back_to_the_free_sources():
    from unittest import mock
    free = [{"title": "Lists", "url": "https://docs.python.org/lists", "snippet": "python lists"}]
    real_search = web.search

    def fake_search(query, search_url=None, brave_key=None):
        if search_url:
            return real_search(query, search_url, brave_key)
        return free
    with mock.patch.object(web.urllib.request, "urlopen", _refuse(403)), \
            mock.patch.object(web, "search", fake_search):
        text = web.search_text({"query": "python lists"}, "https://sear.example")
    assert "https://docs.python.org/lists" in text
    assert "refused JSON results (403)" in text and "Tell the user" in text
