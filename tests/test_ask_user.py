"""Tests for the ask_user tool: checking questions, the agent loop, and the
inline question flow."""
import io
import json
from unittest import mock

import pytest
from rich.console import Console

from superserve import chat, tools, ui


# ---- normalize_questions ----

def test_full_form():
    qs = tools.normalize_questions({"questions": [
        {"question": "Which database?", "header": "Database", "multi_select": False,
         "options": [{"label": "SQLite", "description": "file based"}, {"label": "Postgres"}]}]})
    assert qs == [{"question": "Which database?", "header": "Database", "multi": False,
                   "options": [{"label": "SQLite", "description": "file based"},
                               {"label": "Postgres", "description": ""}]}]


def test_forgiving_forms():
    qs = tools.normalize_questions({"question": "Tabs or spaces?", "options": ["Tabs", "Spaces"]})
    assert qs[0]["options"][1]["label"] == "Spaces"
    assert qs[0]["header"] == "Question 1"
    qs = tools.normalize_questions({"questions": {"text": "Name?", "choices": [{"text": "a"}],
                                                  "multiSelect": "true"}})
    assert qs[0]["question"] == "Name?" and qs[0]["multi"] is True
    qs = tools.normalize_questions({"questions": ["What should the file be called?"]})
    assert qs[0]["options"] == []


def test_limits_and_errors():
    many = {"questions": [{"question": f"q{i}", "options": [str(j) for j in range(9)]}
                          for i in range(6)]}
    qs = tools.normalize_questions(many)
    assert len(qs) == 4 and len(qs[0]["options"]) == 6
    with pytest.raises(ValueError):
        tools.normalize_questions({})
    with pytest.raises(ValueError):
        tools.normalize_questions({"questions": [{"options": ["a"]}]})


def test_format_answers():
    qs = tools.normalize_questions({"questions": [
        {"question": "A?", "header": "Alpha", "options": ["x", "y"]},
        {"question": "B?", "header": "Beta", "options": ["p", "q"], "multi_select": True},
        {"question": "C?", "header": "Gamma"}]})
    text = tools.format_answers(qs, [{"selected": ["y"], "own": ""},
                                     {"selected": ["p", "q"], "own": "and r"},
                                     None])
    assert "- Alpha: y" in text
    assert '- Beta: p, q, "and r" (their own words)' in text
    assert "- Gamma: (skipped this question)" in text
    assert "closed the questions" in tools.format_answers(qs, None)
    assert "can't be asked" in tools.format_answers(qs, None, can_ask=False)


# ---- agent loop ----

def _sse(*events):
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    return io.BytesIO(body.encode())


def _ask_call(args):
    return _sse({"choices": [{"delta": {"tool_calls": [
        {"index": 0, "id": "q1", "function": {"name": "ask_user", "arguments": json.dumps(args)}}]}}]})


def _text(t):
    return _sse({"choices": [{"delta": {"content": t}}]})


ARGS = {"questions": [{"question": "Which style?", "header": "Style", "options": ["Tabs", "Spaces"]}]}


def _turn(ask, replies):
    replies = list(replies)
    history = [{"role": "user", "content": "format my code"}]
    with mock.patch.object(chat, "_open", lambda url, payload: replies.pop(0)):
        reply = chat.agent_turn("http://h", "m", history, ask=ask)
    return reply, history


def test_agent_asks_and_sends_answers_back():
    seen = {}

    def ask(questions):
        seen["q"] = questions
        return [{"selected": ["Spaces"], "own": ""}]

    reply, history = _turn(ask, [_ask_call(ARGS), _text("Using spaces.")])
    assert seen["q"][0]["header"] == "Style"
    tool_msg = [m for m in history if m["role"] == "tool"][0]
    assert "- Style: Spaces" in tool_msg["content"]
    assert reply == "Using spaces."


def test_agent_without_asker_is_told_to_use_defaults():
    reply, history = _turn(None, [_ask_call(ARGS), _text("Assuming spaces.")])
    tool_msg = [m for m in history if m["role"] == "tool"][0]
    assert "can't be asked" in tool_msg["content"]


def test_ask_user_never_needs_approval():
    asked = []
    confirm = lambda name, args: asked.append(name) or False
    replies = [_ask_call(ARGS), _text("ok")]
    history = [{"role": "user", "content": "x"}]
    with mock.patch.object(chat, "_open", lambda url, payload: replies.pop(0)):
        chat.agent_turn("http://h", "m", history, confirm=confirm,
                        ask=lambda qs: [{"selected": ["Tabs"], "own": ""}])
    assert asked == []


def test_bad_questions_go_back_to_the_model_as_an_error():
    reply, history = _turn(lambda qs: pytest.fail("should not ask"),
                           [_ask_call({"questions": []}), _text("sorry")])
    tool_msg = [m for m in history if m["role"] == "tool"][0]
    assert tool_msg["content"].startswith("Error:")


# ---- inline flow ----

QS = tools.normalize_questions({"questions": [
    {"question": "Which style?", "header": "Style", "options": ["Tabs", "Spaces"]},
    {"question": "Which checks?", "header": "Checks", "options": ["lint", "types", "tests"],
     "multi_select": True}]})


def _inline(*inputs):
    feed = iter(inputs)
    con = Console(file=io.StringIO(), width=100, color_system=None)
    result = ui.ask_questions(QS, con=con, input_fn=lambda prompt: next(feed))
    return result, con.file.getvalue()


def test_inline_pick_numbers_and_review_then_send():
    answers, out = _inline("2", "1,3", "")
    assert answers == [{"selected": ["Spaces"], "own": ""},
                       {"selected": ["lint", "tests"], "own": ""}]
    assert "Review your answers" in out and "question 2 of 2" in out


def test_inline_own_answer_and_change_from_review():
    answers, out = _inline("1", "", "1", "use two spaces", "")
    assert answers[0] == {"selected": [], "own": "use two spaces"}  # changed on review
    assert answers[1] is None                                       # skipped
    assert "(skipped)" in out


def test_inline_rejects_bad_numbers_and_can_cancel():
    answers, out = _inline("7", "1,2", "1", "", "c")
    assert answers is None
    assert "pick a number from 1 to 2" in out
    assert "this question takes one answer" in out


# ---- a call written as just its arguments ----

BARE = ('{ "questions": [ { "header": "Language", "question": "Which language?", '
        '"options": [ {"label": "Python"}, {"label": "Java"} ] } ] }')


def test_bare_questions_object_is_treated_as_ask_user():
    shown = []
    replies = [_sse({"choices": [{"delta": {"content": "Sure! Here's a question for you:\n\n"}}]},
                    {"choices": [{"delta": {"content": BARE[:20]}}]},
                    {"choices": [{"delta": {"content": BARE[20:]}}]}),
               _text("Python it is.")]
    asked = []
    history = [{"role": "user", "content": "ask me a question"}]

    class Out:
        def text(self, frag): shown.append(frag)
        def wait(self, label="thinking"): pass
        def line(self, *a, **k): pass
        def tool_call(self, *a): pass
        def tool_result(self, *a): pass
        def declined(self): pass

    with mock.patch.object(chat, "_open", lambda url, payload: replies.pop(0)):
        reply = chat.agent_turn("http://h", "m", history, out=Out(),
                                ask=lambda qs: asked.append(qs) or [{"selected": ["Python"], "own": ""}])
    assert asked and asked[0][0]["header"] == "Language"
    assert "questions" not in "".join(shown)          # the JSON never reached the screen
    assert "Sure! Here's a question" in "".join(shown)
    assert reply == "Python it is."


def test_fenced_bare_questions_object_too():
    assert chat._all_inline_tool_calls("```json\n" + BARE + "\n```")[0][0] == "ask_user"


def test_ordinary_json_is_not_mistaken_for_questions():
    for text in ['{"questions": 3}',
                 '{"questions": [{"q": "a"}]}',
                 '{"questions": [{"question": "a"}], "answers": [1]}',
                 '{"quiz": {"questions": [{"question": "a"}]}}']:
        assert chat._all_inline_tool_calls(text) == [], text
    resp = {"choices": [{"message": {"role": "assistant",
                                     "content": 'Example: {"questions": 3}'}}]}
    assert chat._extract_tool_calls(resp) == []


# ---- questions written as text ----

CALC = """Sure! Before I start creating the files, I'd like to ask a few questions:

1. **Which JavaScript framework would you like to use?**
   - [ ] None (plain JavaScript)
   - [ ] React
   - [ ] Vue.js

2. **Would you like to include a user interface (UI)?**
   - [ ] Yes
   - [ ] No

Please let me know your preferences!"""


def test_questions_in_text_are_recognised():
    intro, args = tools.questions_in_text(CALC)
    assert intro.startswith("Sure! Before I start")
    qs = tools.normalize_questions(args)
    assert [q["header"] for q in qs] == ["JavaScript", "User interface"]
    assert [o["label"] for o in qs[0]["options"]] == ["None (plain JavaScript)", "React", "Vue.js"]
    _, args = tools.questions_in_text("Which one?\n- **React** - components\n- **Vue**: simpler")
    assert args["questions"][0]["options"] == [
        {"label": "React", "description": "components"}, {"label": "Vue", "description": "simpler"}]


@pytest.mark.parametrize("text", [
    "I added the function.\n\nWould you like me to add tests too?",
    "Here's how:\n- run `npm i`\n- start it\n\nDoes that help?",
    "Done. Options:\n1. Use React\n2. Use Vue",
    "Which one?\n```js\nlet a = 1\n```\n- A\n- B",
    "Which one?\n- A\n- B\n\n" + "Here is a long explanation that follows. " * 10,
    "\n".join(f"{n}. Question {n}?\n- a\n- b" for n in range(1, 6)),
])
def test_ordinary_replies_are_not_turned_into_questions(text):
    assert tools.questions_in_text(text) is None


def test_text_questions_open_the_dialog_and_the_model_carries_on():
    seen = {}

    def ask(questions):
        seen["q"] = questions
        return [{"selected": ["None (plain JavaScript)"], "own": ""}, {"selected": ["Yes"], "own": ""}]

    reply, history = _turn(ask, [_text(CALC), _text("Making a plain JS calculator.")])
    assert [q["header"] for q in seen["q"]] == ["JavaScript", "User interface"]
    call = [m for m in history if m.get("tool_calls")][0]
    assert call["tool_calls"][0]["function"]["name"] == "ask_user"
    tool_msg = [m for m in history if m["role"] == "tool"][0]
    assert "None (plain JavaScript)" in tool_msg["content"]
    assert reply == "Making a plain JS calculator."


def test_text_questions_are_left_alone_without_an_asker_or_twice():
    reply, _ = _turn(None, [_text(CALC)])
    assert reply == CALC
    reply, history = _turn(lambda qs: [{"selected": ["React"], "own": ""}] * 2,
                           [_text(CALC), _text(CALC)])
    assert reply == CALC and sum(1 for m in history if m["role"] == "tool") == 1


def test_question_that_ends_mid_line_with_numbered_options():
    text = ("Sure, I can add some basic animations. What type of animations would you like "
            "to add? Here are a few options:\n\n1. **Button Press Animation**: a slight shadow"
            "\n2. **Fade In**: the display fades in\n3. **Shake**: on errors\n\nLet me know!")
    intro, args = tools.questions_in_text(text)
    assert intro == "Sure, I can add some basic animations."
    q = args["questions"][0]
    assert q["question"] == "What type of animations would you like to add?"
    assert [o["label"] for o in q["options"]] == ["Button Press Animation", "Fade In", "Shake"]
    assert q["options"][0]["description"] == "a slight shadow"
