"""Dialogs fit small terminals: buttons and answer boxes stay on screen."""
import asyncio

from textual.app import App
from textual.widgets import Button, Input, OptionList

from superserve import tui

BIG_WRITE = ("write", {"path": "/tmp/big.py",
                       "content": "\n".join(f"line {i} " + "x" * 50 for i in range(80))})
QUESTIONS = [
    {"question": "Which one should SuperServe use here? " * 12, "header": "Pick",
     "multi": False,
     "options": [{"label": f"option {i}", "description": "what it does " * 6}
                 for i in range(9)]},
    {"question": "And this?", "header": "More", "multi": False,
     "options": [{"label": "yes", "description": ""}, {"label": "no", "description": ""}]},
]


class Host(App):
    CSS = tui.SuperServeApp.CSS

    def __init__(self, screen):
        super().__init__()
        self.dialog = screen

    def on_mount(self):
        self.push_screen(self.dialog)


def _shown(screen, widget):
    """Whole widget inside the terminal and inside its dialog."""
    r = widget.region
    box = screen.query_one("#dialog, #qdialog").region
    return (r.height > 0 and r.x >= 0 and r.y >= 0 and r.right <= screen.size.width
            and r.bottom <= screen.size.height and box.contains_region(r))


def _run(screen, test, size):
    async def main():
        app = Host(screen)
        async with app.run_test(size=size) as pilot:
            await pilot.pause(0.1)
            await test(pilot, app)
    asyncio.run(main())


def _buttons_shown(screen):
    return all(_shown(screen, b) for b in screen.query(Button) if b.display
               and b.parent.display and b.parent.parent.display)


def test_big_request_keeps_buttons_on_a_standard_terminal():
    async def t(pilot, app):
        s = app.screen
        assert _buttons_shown(s)
        assert not s.query_one(Button).compact          # room for full-size buttons
        body = s.query_one("#dialog-body")
        assert body.max_scroll_y > 0                    # the rest scrolls
    _run(tui.ConfirmScreen(*BIG_WRITE), t, (80, 24))


def test_short_terminal_flattens_buttons():
    async def t(pilot, app):
        s = app.screen
        assert s.has_class("-short")
        assert all(b.compact for b in s.query(Button))
        assert _buttons_shown(s)
    _run(tui.ConfirmScreen(*BIG_WRITE), t, (100, 14))


def test_narrow_terminal_stacks_buttons():
    async def t(pilot, app):
        s = app.screen
        row = s.query_one("#dialog-buttons")
        assert row.has_class("-stacked")
        ys = [b.region.y for b in s.query(Button)]
        assert len(set(ys)) == 3                        # one above the other
        assert _buttons_shown(s)
    _run(tui.ConfirmScreen(*BIG_WRITE), t, (50, 30))


def test_tiny_terminal_still_shows_every_button():
    async def t(pilot, app):
        assert _buttons_shown(app.screen)
        assert all(b.region.height == 1 for b in app.screen.query(Button))
    _run(tui.ConfirmScreen(*BIG_WRITE), t, (30, 10))


def test_small_request_stays_small():
    async def t(pilot, app):
        s = app.screen
        assert s.query_one("#dialog-body").region.height == 1
        assert not s.has_class("-short")
        assert not s.query_one("#dialog-buttons").has_class("-stacked")
    _run(tui.ConfirmScreen("bash", {"command": "ls"}), t, (120, 40))


def test_tall_terminal_keeps_the_usual_cap():
    async def t(pilot, app):
        assert app.screen.query_one("#dialog-body").region.height == tui.ConfirmScreen.MOST
    _run(tui.ConfirmScreen(*BIG_WRITE), t, (160, 60))


def test_dialog_refits_when_the_terminal_resizes():
    async def t(pilot, app):
        s = app.screen
        assert not s.query_one("#dialog-buttons").has_class("-stacked")
        await pilot.resize_terminal(44, 12)
        await pilot.pause(0.1)
        assert s.query_one("#dialog-buttons").has_class("-stacked")
        assert _buttons_shown(s)
        await pilot.resize_terminal(120, 40)
        await pilot.pause(0.1)
        assert not s.query_one("#dialog-buttons").has_class("-stacked")
        assert not s.query_one(Button).compact
        assert _buttons_shown(s)
    _run(tui.ConfirmScreen(*BIG_WRITE), t, (120, 40))


def test_keys_scroll_the_request_and_still_answer():
    async def t(pilot, app):
        s = app.screen
        body = s.query_one("#dialog-body")
        await pilot.press("pagedown")
        assert body.scroll_y > 0
        await pilot.press("end")
        assert body.scroll_y == body.max_scroll_y
        await pilot.press("home")
        assert body.scroll_y == 0
        await pilot.press("down")
        assert body.scroll_y == 1
        await pilot.press("n")
        assert app.screen is not s
    _run(tui.ConfirmScreen(*BIG_WRITE), t, (80, 24))


def test_question_dialog_fits_small_terminals():
    for size in [(80, 24), (60, 16), (45, 12)]:
        async def t(pilot, app, size=size):
            s = app.screen
            options = s.query_one("#opts0", OptionList)
            assert _shown(s, options), size
            assert _shown(s, s.query_one("#own0", Input)), size
            assert _shown(s, s.query_one("#q0 .qtext-box")), size
            assert options.region.height >= 3
        _run(tui.QuestionScreen(QUESTIONS), t, size)


def test_question_dialog_short_terminal_hides_hints():
    async def t(pilot, app):
        s = app.screen
        assert s.has_class("-short")
        assert not s.query_one("#qhelp").display
        assert s.query_one("#own0", Input).compact
    _run(tui.QuestionScreen(QUESTIONS), t, (60, 16))


def test_question_dialog_review_buttons_fit():
    many = [{"question": f"Question number {i}? " * 4, "header": f"Q{i}", "multi": False,
             "options": [{"label": "a", "description": ""}]} for i in range(8)]

    async def t(pilot, app):
        s = app.screen
        s._show(len(many))
        await pilot.pause(0.1)
        assert _buttons_shown(s)
        assert s.query_one("#review-scroll").max_scroll_y > 0
    _run(tui.QuestionScreen(many), t, (60, 18))


def test_question_dialog_whole_when_there_is_room():
    async def t(pilot, app):
        s = app.screen
        text = s.query_one("#q0 .qtext-box")
        assert text.max_scroll_y == 0                   # the question isn't cut
        assert s.query_one("#opts0", OptionList).region.height == tui.QuestionScreen.OPTIONS
    _run(tui.QuestionScreen(QUESTIONS), t, (120, 50))
