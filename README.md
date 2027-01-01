# SuperServe

**Local, zero-cost AI-assisted coding.** SuperServe runs a local coding model
entirely on your computer and wires it into the **pi** coding agent, so you get
AI-assisted coding without paying per-token API fees.

SuperServe includes a small **tool-call proxy** that sits between pi and the
model engine so pi can run commands and roam the filesystem.

```
┌──────────────┐  OpenAI-API   ┌──────────────┐  proxy/rewrite  ┌────────────┐
│   pi agent   │ ───────────▶ │  SuperServe  │ ───────────────▶ │  Ollama    │
│  (local)     │     :11435   │    proxy     │      :11434     │ local model│
└──────────────┘              └──────────────┘                 └────────────┘
```

## How the tool proxy helps

Ollama sometimes returns a model's tool call as raw JSON inside `content`
instead of the structured OpenAI `message.tool_calls` array that pi requires.
When that happens pi prints the JSON as text and never runs the command. The
SuperServe proxy buffers each response, detects the inline JSON tool call, and
rewrites it into proper `finish_reason: "tool_calls"` streaming format so pi
executes the tool and reads the result.

## Requirements

- Linux or macOS, with **Python 3.9+**
- **Ollama**: `superserve setup` installs it for you: on Linux it downloads
  it into your home folder (no sudo), on macOS it uses Homebrew. Or install it
  yourself from [ollama.com](https://ollama.com) (the macOS app works too:
  SuperServe finds it even when `ollama` isn't on your `PATH`)
- On macOS, the built-in `python3` (from `xcode-select --install`) is enough
- A GPU or CPU with enough resources for the model (see below)
- Optional: the **pi** coding agent, to use SuperServe's model inside pi

## Install

SuperServe isn't published on the npm registry: it installs straight from
this GitHub repo, so you need access to the repo.

From GitHub, using npm (it sets up its own Python environment on first run):

```bash
npm install -g github:unprofessionalmemer/superserve
superserve setup       # once: download Ollama and the models, set up pi
superserve             # chat with the agent in the current folder
```


From GitHub, using pip:

```bash
pip install git+ssh://git@github.com/unprofessionalmemer/superserve
superserve setup
```

From source:

```bash
git clone git@github.com:unprofessionalmemer/superserve.git ~/.SuperServe
cd ~/.SuperServe && ./install.sh
```

Setup downloads the two models SuperServe comes with (about 12 GB together):
**ornith:9b** to chat and code, and **mimo-v2.6** for accelerated generation's
helpers and for reading images. `superserve setup -m <model>` picks another
chat model; `MODEL=...` does the same for `./install.sh`, and `HELPER_MODEL=`
(empty) skips the second model.

`superserve` is on your `PATH`, so run it from whichever project you're working
in. The chat starts the model server by itself if it isn't running.

### Updating

```bash
superserve update            # install the newest version
superserve update --check    # only say whether there's one
```

It works out how SuperServe was installed and updates it the same way:

- **From source:** it moves the clone forward to its remote branch and lists
  the new commits. If the dependencies changed, it reinstalls them into
  `.venv`. Your own commits and uncommitted changes are never overwritten; if
  they're in the way, it says so and stops.
- **With npm:** it runs `npm install -g github:unprofessionalmemer/superserve`
  again, and the launcher then refreshes its Python environment.
- **With pip:** it reinstalls from the address you installed from.

If the pi proxy is running, it's restarted so it runs the new version. Chats
that are already open keep the old version until you restart them.

To use SuperServe's model inside pi instead, run `superserve up`, then in pi run
`/reload` and pick the SuperServe model with `/model` (or `Ctrl+P`).

## Commands

Run `superserve -h` for this overview, or `superserve <command> -h` for a
command's options.

```text
Chat
  superserve                 chat with the agent in this folder (full screen)
  superserve --inline        the same chat, scrolling in the terminal instead
  superserve chat -c         continue the last chat in this folder
  superserve chat -r <id>    resume a saved chat (see `sessions`)
  superserve ask "<q>"       one question, answer printed

Server
  superserve up / down       start / stop the model server and the pi proxy
                             (down also stops the helper server)
  superserve status          what is running and installed
  superserve doctor          check the whole setup and suggest fixes
  superserve update          update SuperServe (--check: only see if there's one)

Models
  superserve models          list downloaded models (size in GiB and GB, tool support)
  superserve models rm X     delete a model to free disk space
  superserve models rename X Y  give a model another name
  superserve models pull X   download a model (also hf.co/<user>/<repo>)
  superserve models search Q find models on Hugging Face to run locally
  superserve models use X    make a model the default (also openai/gpt-5, …)
  superserve models cloud P  list a cloud provider's models

Cloud keys
  superserve keys            which cloud providers have API keys
  superserve keys set P      save a key (asked for hidden)
  superserve keys remove P   forget a saved key
  superserve providers       list providers; add / remove / test custom ones

Sessions & settings
  superserve sessions        list saved chats (--all for every folder)
  superserve config          show settings
  superserve config set K V  change one (model, auto_approve)

Setup & pi
  superserve setup           install Ollama, download the model, set up pi
  superserve pi install      point the pi coding agent at SuperServe
  superserve proxy start     the tool-call proxy pi talks to (also: stop)
```

`chat` and `ask` take `-m/--model <name>` to use another model for one run and
`-y/--yes` to skip approval questions; `chat` also takes `--inline` /
`--fullscreen`. These work on plain `superserve` too:
`superserve -m qwen2.5-coder:7b`.

The older command names (`start`, `stop`, `serve`, `stop-proxy`, `go`, `pull`,
`pi-install`, `install`) still work, but they're no longer listed.

## The chat

`superserve` opens the chat **full screen**:

```
 ✦ SuperServe   ornith:9b   ~/projects/app
┌───────────────────────────────────────────────┬──────────────────────────────┐
│ › why does the login test fail?               │ MODEL                        │
│ ⏺ bash  pytest tests/test_login.py            │ runs on  ████████░░░░        │
│   ⎿ 1 failed, 4 passed  … +38 lines           │          GPU 61% · CPU 39%   │
│ The test expects a 302 but the view now…      │ memory   9.3 GB (5.6 on GPU) │
│                                               │ window   4,096 tokens        │
│                                               │ SPEED    8.8 tok/s · 1st 0.3s│
│                                               │ CONTEXT  ▰▰▱▱▱▱ 22%          │
│                                               │ SESSION · ACTIVITY · FILES   │
├───────────────────────────────────────────────┴──────────────────────────────┤
│ ▏message…                                                                    │
└ ⠹ writing · 8.7 tok/s · 120 tokens           context ▰▰▱▱ 22%   Esc stop ────┘
```

The **side panel** (Ctrl+B to show or hide; hidden at first on narrow
terminals) shows:

- **Model:** size and quantization, how it is split between **GPU and CPU**,
  memory use, its context window, and when Ollama will unload it.
- **Speed:** the last reply's total time, time to first token, writing speed
  (tokens/s), reading speed, tokens written, and how long the model took to load.
- **Context:** how much of the model's context window the conversation uses.
  It turns yellow at 75%, and red when the oldest messages no longer fit and
  are being cut off.
- **Session:** id, start time, message count, approval mode.
- **Activity and files:** every tool call with ✓ / ✗ / ⊘ (declined), and the
  files the agent read or changed.

The bottom bar shows what is happening right now (`loading the model`,
`thinking`, `writing · 8.7 tok/s`, `waiting for your answer`) and the context
meter. Keys: **Enter** send · **Alt+Enter / Ctrl+J** new line · **↑ / ↓**
earlier messages · **Esc** stop the reply · **Ctrl+C** copy the selected text
(or stop the reply when nothing is selected) · **Ctrl+T** toggle auto-approve ·
**Ctrl+R** add a reference (an image from the clipboard) · **Ctrl+L** new chat
· **Ctrl+Q** quit.

**Select text, then right-click it** for a menu that works on what you
selected. Select by dragging over the text with the left button; it can span
lines and messages. Then hold the right button, drag onto an option and let go
to pick it (let go anywhere else to close the menu), or right-click quickly and
the menu stays open for a normal click. With nothing selected, a right-click
only says to select something first.

- **Text from a reply** (code included): **Reply** quotes it in your next
  message (shown above the input; click that line to cancel), **Copy** copies
  it, and **Elaborate** asks the model to go into more depth on it straight
  away.
- **Text from anything else** (your messages, notes, tool lines): **Copy**.

Line numbers in code blocks are never part of what's copied or quoted.

In `/sessions`, click an id to copy it, then paste it after `/resume`.

**The terminal's tab title** says what SuperServe is up to: `superserve` while
it waits for you to type, `(Fiddling) superserve` while the model works (a
different word each turn), and `(Needs you) superserve` when an approval or a
question is waiting, so you can tell from another tab. When you quit, the
earlier title comes back. Konsole normally names tabs `folder : program`, so
SuperServe switches its own tab to the title it sets while it runs and
switches it back afterwards. This works in both the full-screen and the inline
chat.
The full-screen chat shows the same word in its top bar, `(Fiddling) SuperServe`,
fading gently in and out while the model works (and `(Needs you)` in yellow
while it waits on you).

`superserve --inline` (or `superserve config set interface inline`) gives the
chat that scrolls in the terminal instead, which suits SSH sessions and small
windows. It shows the same numbers in a line under each reply:

```
  ⏱ 2.8s · 8.4 tok/s · 21 tokens · context ▰▱▱▱▱▱▱▱ 16% 664/4.1k
```

Both chats work the same way otherwise. The chat is a **full coding agent**, not just a chat. It talks to the local
model with a tool set — `bash`, `read` (images too), `write`, `edit`, `ls`, `ask_user`,
`web_search` and `web_fetch` — so it can run commands, browse and edit files,
look things up online, and answer in text, like pi but without pi involved. `edit` replaces one exact snippet in a file, so the model can change a
few lines without rewriting (and possibly mangling) the whole file.

- **Answers are rendered markdown**, streamed as the model writes them: headings,
  lists and syntax-highlighted code instead of raw `**` and backticks.
- **Keys (inline chat):** Enter sends · **Alt+Enter** adds a new line ·
  **↑ / ↓** go through earlier messages (kept between chats, and shared with
  the full-screen chat) · **Ctrl+C** stops the current reply · **Ctrl+D** quits.
- **Commands:** `/help`, `/model [name]` (show or switch the model for this
  chat), `/auto` (toggle approvals), `/limits off` (lift the tool limits for
  this chat), `/clear` (fresh conversation),
  `/sessions`, `/resume <id>`, `/exit`. Press Tab after `/` to complete.
- **Every chat is saved** as you go, under `~/.local/share/superserve/sessions`.
  `superserve chat -c` picks up the last one in the current folder;
  `superserve sessions` lists them.
- When there is nothing to show yet — the model is loading, or it is writing out
  a tool call such as a whole file — a `⋯ thinking 5s` / `⋯ preparing a tool
  call 12s` status counts up so you know it's still working.

**SuperServe asks you when your request leaves a choice open.** If you ask
for something that could go several ways, like "add a database" or "make a
backup script", the agent can stop and ask first instead of guessing:

```
 ✓ Database   □ Language   □ Framework    Review
 Which database would you like to add?
 Pick one
   ● 1. SQLite      file based, nothing to install
   ○ 2. PostgreSQL
   ○ 3. MongoDB
 ┌──────────────────────────────────────────────┐
 │ Or type your own answer, then Enter…         │
 └──────────────────────────────────────────────┘
```

Each question has its own tab. Pick with ↑ ↓ and Enter or a number key, or
type your own answer in the box. ← → or Tab move between tabs. The
**Review** tab lists every answer, flags any you skipped, and sends them with
Enter; you can go back and change anything first. Esc closes the questions
without answering, and the agent then carries on with sensible defaults and
says what it assumed. The inline chat asks the same questions one at a time
(type a number, several like `1,3`, or your own words), then shows a review
step where any answer can be changed. With no one to ask (`ask` in a script),
the agent is told to go with defaults.

In testing with qwen2.5-coder:14b, the agent asked on most open-ended requests
it hadn't seen before (5 of 8) and never on specific ones (0 of 8), such as
"create todo.txt containing buy milk".

**SuperServe asks before it changes anything.** Before running a `bash`
command, writing a file or editing one, it shows what it wants to do, as a
highlighted command, the file's contents, or a diff, and waits:

```
╭─ SuperServe wants to edit a file ─────────────╮
│ demo.txt                                      │
│ -beta                                         │
│ +BETA                                         │
╰───────────────────────────────────────────────╯
  Allow? yes / no / always this session (Enter = no) ›
```

Pressing Enter means no. `a` allows everything for the rest of the chat, and
`/auto` turns asking off and on. `-y/--yes` (or `superserve config set
auto_approve true`) skips the questions entirely. `read` and `ls` never ask.

#### Commands and passwords

Commands the agent runs get no terminal, so nothing can read your keys
behind the chat's back. Programs that ask for a password on the terminal
(`sudo`, `ssh`, `git` credentials) fail at once instead of waiting.
`sudo` and `doas` run with `-n`, so they never try a password: sudo rules
that need none still work, and failed tries can't count towards
pam_faillock locking your account. `su` can't be told not to ask, so it
isn't run at all, and `su`, `sudo` or `doas` called by full path (like
`/usr/bin/su`) are refused. When a command needs your password, the agent
tells you the command to run yourself.

#### Tool limits

So that a confused model can't loop forever, one message gets at most 12 tool
steps, a command may run for 120 seconds, and 32,000 characters of a command's
output are passed back to the model (a long file is read in parts of that size
too). For long jobs (big builds, test suites,
migrations), `/limits off` (or `/nolimits`) lifts them for the current chat:

- no cap on tool steps per message
- no time limit on commands
- command output kept up to about half the context window, so one huge output
  can't push the conversation out of the model's memory

Esc (full screen) or Ctrl+C (inline) still stops it at any time. `/limits`
shows the current state, and `/limits on` brings the limits back. The setting
belongs to that chat: it's kept when you resume it, and a new chat or `/clear`
starts with the limits on. While they're off, the status bar says "no limits".

#### Transparent terminals

If your terminal is see-through (or has a background image), type
`/transparent` in the full-screen chat: SuperServe stops painting its own
background, bars and code-block shading, so the terminal's background shows
through. Code blocks get a coloured edge instead, and dialogs keep a solid
background so they stay readable. It's remembered for next time
(`superserve config set transparent true` does the same); `/transparent off`
goes back. While it's on, plain named colours (like the yellow of a warning)
come from your terminal's palette. The inline chat always shows the
terminal's own background.

#### Animations

The full-screen chat moves where it helps you tell what's going on:

- a command that's running gets a spinner and a timer, and its ✓ or ✗
  glows for a moment when it finishes
- the context meter rolls to its new level, shades from green to yellow to
  red as it fills, and blinks when the chat had to be squeezed to fit
- the approval and question dialogs slowly pulse, so you notice them
- "▲ memory 93%" glows in the status bar when this computer's memory is
  getting short, before the memory guard has to step in
- "⧉ copy" on a code block turns into "✓ copied"
- the side panel's numbers roll to new values, and its bar shimmers while a
  model spins up
- a force stop flashes the lines around the text box red
- new parts of the chat fade in, and the title shimmers when it starts
- a caret (▍) follows the reply as it's written, and blinks while the
  model pauses
- if you scroll up while a reply keeps going, "↓ new output below" pulses
  above the text box; click it to jump to the end
- files in the side panel glow for a moment after a tool touches them:
  green when SuperServe created one, yellow when it changed one
- "⚠ auto-approve" pulses amber in the status bar for as long as commands
  run without asking (Ctrl+T)
- the terminal tab's title gets a spinner while SuperServe works, so you
  can tell from another tab that it's still going; "● (Needs you)" blinks
  when it's waiting on you
- the button you pick in a dialog lights up for a moment before it closes
- a reference you paste lights up where it's listed above the text box

If you prefer less motion, or you're on a slow connection where redraws
flicker, type `/animations off` (or `superserve config set animations
false`). Everything stands still at once, spinners turn into `⋯`, and the
caret stays solid.
`/animations on` brings them back. The inline chat follows the same setting
for its spinner.

#### Force stop

Esc stops a reply, but the model stays loaded. A model too big for your
computer can make it swap until it barely responds. **Force stop** ends the
model's process at once and frees its memory (Ollama itself keeps running,
and the next message loads the model again):

- the red **■ force stop** button in the status bar while SuperServe works
- Ctrl+K, or Esc a second time while it's stopping
- `/forcestop` in the chat (works while it's answering too)
- `superserve force-stop` from another terminal, when the chat isn't responding

SuperServe also protects you by itself:

- **Too big:** a model bigger than your memory plus the graphics card's
  (with 2 GB to spare) isn't run: you're told its size and what fits. Sending
  the message again runs it anyway. `superserve models` marks such models ⚠.
- **Out of memory:** while a local model works, SuperServe watches memory
  (Linux). If it's almost gone (or swap is nearly full and memory is low), the
  model is force-stopped and you're told why. If memory was already short when
  the message was sent, it waits for things to get much worse first, so a busy
  computer isn't mistaken for a runaway model.

A model server run as a system service (another user) can't have its
processes ended: those models are asked to unload instead.

#### Replies that get stuck

Small models sometimes fall into a loop and write the same words over and
over. SuperServe notices, stops the model, and takes the repeats out of the
reply and out of the chat's history (where they could set it off again). Say
"continue" if the answer wasn't complete. When it happens in the model's
thinking or in a tool call, nothing is run and the model is asked to try
again, up to twice. This stays on with `/limits off`. Code gets more room, as
does a message that asks for repetition ("say hello 100 times").

### Internet access

The agent can look things up: `web_search` finds documentation and answers,
and `web_fetch` reads a page as plain text (long pages in pieces).

- **Search needs no account.** By default it asks free public services at
  once: Stack Overflow (through the Stack Exchange API), MDN, Wikipedia,
  DuckDuckGo's instant answers and, for weather questions, Open-Meteo. That
  covers most coding questions, but not news or other live information. For full
  web search, point `search_url` at a [SearXNG](https://docs.searxng.org)
  server (you can run one yourself), or put a Brave Search API key in the
  `BRAVE_API_KEY` environment variable.
- **SearXNG needs JSON turned on.** SuperServe reads its results as JSON,
  which SearXNG refuses (403 Forbidden) until its `settings.yml` allows it:

  ```yaml
  search:
    formats:
      - html
      - json
  ```

  Restart SearXNG afterwards. If its limiter (bot detection) is on, it may
  answer 429 instead; allow your address in `limiter.toml` or turn
  `server: limiter` off for a private server. `superserve doctor` tests the
  server. While it fails, searches use the free sources and the agent tells
  you why.
- **Pages:** scripts, styles and navigation are dropped, code keeps its
  layout, and Stack Overflow questions come with their best answers.
- **It asks before opening a page** that neither you nor a search result
  mentioned, since a small model sometimes makes up addresses. Pages from
  your messages or from search results open without asking.
- Turn it off with `superserve config set web false`. Only your search
  words and the pages it opens are sent anywhere; your code isn't.

### References

A **reference** is an image you give the agent: a screenshot of an error, a
design to copy, a diagram. Copy the image (or take a screenshot to the
clipboard), then **paste it with Ctrl+V** in either chat, or type `/ref`
(Ctrl+R also works in the full-screen chat). It goes with your next message,
and you can add several.

- **Pasting:** Ctrl+V adds the clipboard's image; when there's no image, it
  pastes the clipboard's text as usual. Image files pasted in the terminal's
  own way (copied in a file manager, or dragged onto the terminal) become
  references too, as long as the paste is nothing but full paths to images.
  Terminals that take Ctrl+V for themselves (on macOS, Cmd+V) send nothing
  when the clipboard holds only an image: SuperServe takes that as a cue to
  look for one.

- `/ref` takes the image on the clipboard; `/ref path/to/image.png` adds a
  file instead; `/ref list` shows what's waiting; `/ref clear` removes them.
- The clipboard is read with `wl-paste` on Wayland (the `wl-clipboard`
  package), `xclip` on X11, and `osascript` on macOS, which is built in.
  An image file copied in a file manager works too.
- PNG, JPEG, GIF, WebP and BMP, up to 20 MB. Images are kept under
  `~/.local/share/superserve/references/`, and saved chats only name them.
- **Models that can't see** (ornith, qwen2.5-coder) get a detailed
  description instead: `mimo-v2.6` (the `vision_model` setting) reads each
  reference once, writing out every bit of text in it exactly, and the
  layout and colors. Ollama swaps the two models on the GPU, which takes
  10–20 s. A model that can see images (Ollama lists it with the "vision"
  capability) gets the image itself.
- The agent can read image files in your project too: `read` on a `.png`
  returns what the vision model sees in it.

### Thinking

While the model works, the chat shows `⠋ thinking 4s` where its reply will
go. Models that reason before answering (for example `qwen3`) stream that
reasoning there; afterwards it folds to `∴ thought for 12s`, which you can
click to read again. qwen2.5-coder doesn't reason by itself, so with the
`think` setting on (the default) SuperServe asks it to start each new task
with a short plan, which shows up the same way. It's never kept in the
conversation, so it doesn't use up the context window. Turn it off with
`superserve config set think false` for slightly faster replies.

### One-off questions

`superserve ask "..."` runs one agent turn and prints the answer: rendered in a
terminal, plain text when piped. Text piped in is added to the question:

```bash
superserve ask "what does the Makefile in this folder do?"
cat app.py | superserve ask "is there a bug in this?"
git diff | superserve ask "write a commit message for this" > msg.txt
```

With no terminal to ask on and without `--yes`, commands and file changes are
declined rather than run unattended.

### Settings

`superserve config` shows the settings, stored in
`~/.config/superserve/config.json`:

| setting        | default             | meaning                                        |
|----------------|---------------------|------------------------------------------------|
| `model`        | `ornith:9b`         | model for chat and ask (`superserve models use`) |
| `auto_approve` | `false`             | run commands and file changes without asking   |
| `interface`    | `fullscreen`        | `fullscreen`, or `inline` to scroll in the terminal |
| `context_length` | `49152`           | the model's context window in tokens (see below) |
| `accel`        | `regular`           | accelerated generation for new chats: `regular`, `accelerated` or `turbo` |
| `helper_model` | `mimo-v2.6`         | the model accelerated generation's helpers use |
| `web`          | `true`              | let the agent search the internet and read pages |
| `search_url`   | (empty)             | a SearXNG server for full web search          |
| `think`        | `true`              | ask the model for a short plan, shown as its thinking |
| `vision_model` | `mimo-v2.6`         | reads references for a model that can't see images |

## Accelerated generation

Salvaged from the old *accelerated-generation* (accelgen) pi addon. With it
on, the agent gets an `accelgen` tool that hands work to **helper agents**.
Helpers run on `mimo-v2.6` (the `helper_model` setting), a 9B model made for
code and agent work, several at a time, each in its own fresh context, while
the main chat stays on its own model.

Turn it on with `/accel accelerated` (or `turbo`) in a chat, or **Ctrl+G** in
full screen. Make it the default with `superserve config set accel accelerated`.
The input box border changes color to match the profile. It shimmers while
idle in an accelerated profile, and a highlight sweeps along it while
SuperServe works, as accelgen's editor border did.

| profile       | helpers at once | context per helper | border  |
|---------------|-----------------|--------------------|---------|
| `regular`     | off             |                    | gray    |
| `accelerated` | 2               | 8k tokens          | gold    |
| `turbo`       | 4               | 4k tokens          | orange  |

The agent can send one task, several tasks in parallel, a goal that is split
into parallel tasks automatically, a chain (each task gets the previous
result through `{previous}`), or a **workflow**:

- `feature`: recon (2 in parallel), then plan, implement and review
- `review`: collect the current change, review it, then run the tests
- `debug`: reproduce, fix, then verify independently

Built-in helpers: `worker`, `scout`, `architect`, `reviewer`, `debugger`,
`sprinter`, `triage` and `patcher`. `/accel` lists them, and `/accel workflows`
shows which helper does each phase in the current profile. Helpers still
need your approval for commands and file changes, and the dialog says which
helper is asking. Esc stops all of them.

**Your own helpers** are Markdown files in `~/.config/superserve/agents/`:

```markdown
---
name: tester
description: writes unit tests for a module
tools: read, write, edit, bash
model: qwen2.5-coder:7b        # optional, defaults to helper_model
profiles: [accelerated, turbo] # optional, defaults to both
---
You write focused pytest tests. Read the module first...
```

A project can keep helpers in `.superserve/agents/`. Those load only after
`/accel project`, because their prompts come from the project's files.

**How it fits on one GPU, and what it costs.** The main model and the helper
model don't fit in an 8 GB GPU together. So while helpers work, SuperServe
unloads the main model and runs the helper model on a second Ollama server
(port 11436) that answers several requests at once. When the helpers finish,
the helper model is unloaded and the main model loads again. Measured with
mimo-v2.6 on an RTX 5060 laptop (8 GB):

| | |
|---|---|
| 1 request              | 59 tok/s |
| 2 at once × 8k         | 109 tok/s in total, 6.1 GB, all on the GPU |
| 4 at once × 4k         | 208 tok/s in total, 6.2 GB, all on the GPU |
| starting the helpers   | 10–16 s |
| reloading the main model after | 10–60 s |

mimo-v2.6 reasons before it answers, and that reasoning counts in these
numbers, so a helper writes somewhat fewer words of answer per second than
the figures suggest. The previous helper model, qwen2.5-coder:7b, measured
60 / 114 / 209 tok/s; it still works (`superserve config set helper_model
qwen2.5-coder:7b`).

So a hand-off costs up to about a minute of model swapping. It pays off for
work that splits into parts and would take the main model several minutes. It
doesn't pay off for a quick question.

**Keeping helpers on track.** A small model makes mistakes a bigger one
mostly doesn't: it edits code it imagined, says it's done when it isn't, stops
halfway to ask, or writes the same thing until its context is full. Helpers
guard against all of these:

- the files a task names are included with it, so a helper starts from the
  real code
- a helper can't overwrite a file it hasn't read, and edits sent before
  seeing a file are held back
- edits forgive whitespace differences, undo double-escaped `\n`, show the
  result, and on a miss show the closest real lines
- after each helper, changed Python files are checked for syntax errors,
  functions defined twice, misplaced docstrings, undefined names and broken
  local imports, and the helper gets two chances to fix what's found
- if its edits still aren't right, the helper writes out the whole file (small
  files only), which is checked and then applied with your approval as usual
- replies are capped at 2,048 tokens, and a helper stops after 3 minutes of
  work (time spent waiting for your approval doesn't count)

Measured with four different tasks (add docstrings, add a parameter, write
and run tests, rename a function across files), each run 20 times with
qwen2.5-coder:7b helpers (not yet repeated with mimo-v2.6):

| | tasks done right | time per round | stuck rounds |
|---|---|---|---|
| before | 14/60 (23%) | 19–95 s | 3 in 15 |
| after  | 65/80 (81%) | 27 s | none |

Results can still be wrong in ways the checks can't see, such as a
docstring that was never added. So each result lists the files a helper
changed and asks the main model to read them, and the approval dialog shows
every edit before it happens. `superserve status` shows the profile, helper model and
helper server, and `superserve down` stops the helper server along with the
others.

## Where Ollama lives

If Ollama isn't on your `PATH`, SuperServe installs it **for your user only**
(no sudo needed):

```text
~/.local/share/superserve/ollama/bin/ollama   # npm or pip install
~/.SuperServe/.ollama/bin/ollama              # source checkout (install.sh)
```

The CLI auto-detects these locations, so `superserve up`/`status`/`doctor`
work whether Ollama is on your `PATH` or installed by SuperServe.

In a source checkout, the `superserve` command is linked into `~/.local/bin`
(which is on `PATH`), so it can be run from any directory. `superserve pi
install` recreates that link automatically.

Small local models can be over-eager to call tools, turning a simple text question
into an unexpected command or file write. To keep the behavior sane, SuperServe
ships a project instruction at `.pi/APPEND_SYSTEM.md` that steers the model to
answer normal questions in text and only use tools when the task truly needs to
inspect or change files, code, or the system.

For SuperServe to work that way in any working directory, the same guidance is
also written to your user-level pi config at `~/.pi/agent/APPEND_SYSTEM.md`.
(pi reads that file when it starts; run `/reload` or restart pi after adding it.)

## Choosing a model

SuperServe defaults to **`ornith:9b`**, an open model made for agentic coding.
It supports the **tool calls** the agent needs (`read`, `bash`, `edit`, `write`,
`web_search`, …), reasons before it answers (shown as its thinking), and at
5.6 GB fits entirely on an 8 GB graphics card.

On the same four real tasks (answer a weather question, look up an answer
online, write a Node calculator without `eval`, fix a bug so the tests pass),
run through SuperServe on an RTX 5060 with 8 GB:

| Model tag           | Size   | On an 8 GB GPU | Tasks passed | Time  |
|---------------------|--------|----------------|--------------|-------|
| `ornith:9b`         | 5.6 GB | fully on GPU   | 4 / 4        | 90 s  |
| `mimo-v2.6`         | 6.6 GB | fully on GPU   | 3 / 4        | 120 s |
| `qwen2.5-coder:14b` | 9.0 GB | 55% on GPU     | 2 / 4        | 238 s |

mimo-v2.6 did the calculator correctly but saved it outside the folder it was
working in. qwen2.5-coder:14b, the previous default, still works but is slower
here because part of it runs on the CPU. Models that reason by themselves (Ollama
lists them with the "thinking" capability) show their own reasoning; for the
others, SuperServe asks for a short plan instead (the `think` setting).

> ⚠️ **Why not deepseek-coder-v2:lite?**
> `deepseek-coder-v2:lite` on Ollama ships with only `completion`/`insert` capabilities and **no tool support**,
> so agent requests fail with `error: does not support tools`.

To use another model:
```bash
superserve models pull qwen2.5-coder:14b
superserve models use qwen2.5-coder:14b      # default for chat and ask
superserve pi install -m qwen2.5-coder:14b   # and for pi
```

`superserve models` shows each model's size in GiB (what Ollama and most Linux
tools count) and GB (what disks and file managers count), with a bar to spot
the big ones, plus the total and the free space where Ollama keeps them. To
free space, delete models you don't use:

```bash
superserve models rm deepseek-coder-v2:lite             # asks first
superserve models rm old-model:7b other-model:3b -y     # several, without asking
```

It warns when a model is the default, the helpers' model or the one that reads
references.

Long names, like the ones from Hugging Face, can be shortened:

```bash
superserve models rename hf.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF:Q6_K coder:7b
```

Renaming takes no extra space or download (Ollama shares the files). Settings,
saved chats and pi's model list that used the old name switch to the new one. Models built on the same base share files, so deleting one of them
can free less than its size.

### Models from Hugging Face

Ollama can run any GGUF model on [Hugging Face](https://huggingface.co), not
just the ones in its own library. Search for one, then download it by name:

```bash
superserve models search qwen coder 7b
superserve models pull hf.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF
superserve models use hf.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF:Q6_K
```

GGUF repositories hold the model in several sizes (quantizations: Q8_0 is
closest to the original, Q2_K the smallest). Without one in the name, `pull`
picks the best that fits your graphics card while leaving about 2 GB for the
context window, and says which it picked. To choose yourself, add it to the
name: `hf.co/<user>/<repo>:Q4_K_M`. A huggingface.co link works too.

The search shows each model's pick and size for your GPU, and whether its chat
template supports tools (✓). Chat and ask need tools to edit files and run
commands. Repositories that only have split files, and models that aren't
GGUF (safetensors), can't be downloaded this way.

Hugging Face's hosted models are a cloud provider instead: see below.

### Cloud models

SuperServe runs locally and for free by default, but it can also use a cloud
model with your own API key. Name the model as `provider/model`:

```bash
superserve keys set openai                 # paste the key (hidden)
superserve models cloud openai             # the models your key can use
superserve -m openai/gpt-5                 # one chat
superserve models use anthropic/claude-sonnet-5-5   # the default
```

In a chat, `/model openai/gpt-5` switches the current conversation.

| Provider     | Name in models | Key from (or `keys set`)          |
|--------------|----------------|-----------------------------------|
| OpenAI       | `openai/…`     | `OPENAI_API_KEY`                  |
| Anthropic    | `anthropic/…`  | `ANTHROPIC_API_KEY`               |
| Google       | `gemini/…`     | `GEMINI_API_KEY`, `GOOGLE_API_KEY` |
| OpenRouter   | `openrouter/…` | `OPENROUTER_API_KEY`              |
| Groq         | `groq/…`       | `GROQ_API_KEY`                    |
| DeepSeek     | `deepseek/…`   | `DEEPSEEK_API_KEY`                |
| Mistral      | `mistral/…`    | `MISTRAL_API_KEY`                 |
| xAI          | `xai/…`        | `XAI_API_KEY`                     |
| FreeGate     | `freegate/…`   | `FREEGATE_API_KEY`                |
| Hugging Face | `huggingface/…` (or `hf/…`) | `HF_TOKEN`           |

#### FreeGate

[FreeGate](https://firesafety.men) is an invite-only gateway that serves free
models through one OpenAI-compatible endpoint, with daily budgets per model.
Redeem an invite there, sign in, and copy the `fg_live_…` key (it's shown once):

```bash
superserve keys set freegate
superserve models cloud freegate       # the models your account can use
superserve -m freegate/oss-120b
```

`qwen38` is the only FreeGate model that sees images; for the others, the
local `vision_model` describes references. FreeGate is run by one person,
forwards requests to other providers (such as Groq) with the operator's own
credentials, and can read what you send through it. Your code and messages go
there too, so read its terms and privacy page before using it for private work.

#### Hugging Face (hosted)

Hugging Face's Inference Providers run open models on its partners' servers
(Together, Fireworks, Groq, …) behind one address, billed to your Hugging Face
account, with a small free monthly allowance. Make a token with the "Make calls
to Inference Providers" permission at huggingface.co/settings/tokens:

```bash
superserve keys set huggingface
superserve models cloud huggingface              # the models you can use
superserve -m huggingface/Qwen/Qwen3-Coder-30B-A3B-Instruct
superserve -m huggingface/Qwen/Qwen3-Coder-30B-A3B-Instruct:fastest
```

After the model, `:fastest` or `:cheapest` picks a host by speed or price, and
`:together` (or another host's name) picks that host. SuperServe reads from
Hugging Face's model list which models see images and which have a host that
runs tools.

#### Custom providers

Any other service that speaks the OpenAI chat format can be added as a
provider. That includes hosted ones (Together, Fireworks, Azure, a company
gateway) and servers on your own machine or network (LM Studio, llama.cpp,
vLLM).

```bash
superserve providers add together https://api.together.xyz/v1   # asks for the key
superserve providers add lmstudio http://localhost:1234/v1 --no-key
superserve providers test lmstudio       # checks the address and key, lists models
superserve -m lmstudio/qwen3-8b
```

The address is the part before `/chat/completions`, usually ending in `/v1`.
Options for `providers add`:

| Option                   | What it does                                          |
|--------------------------|-------------------------------------------------------|
| `--key KEY`              | the API key (otherwise it's asked for, hidden; press Enter if it needs none) |
| `--no-key`               | it needs no key, e.g. a local server                  |
| `--key-env VAR`          | read the key from this environment variable           |
| `--header 'Name: value'` | send an extra header with every request (repeatable), e.g. `'api-key: …'` for Azure |
| `--vision`               | its models can see images, so references go to them directly |
| `--label NAME`           | the name shown in SuperServe                          |

- **List:** `superserve providers` shows every provider with its address, key
  state and image support; keys and header values are never shown whole.
- **Change:** run `providers add` again with the same name; settings you leave
  out are kept.
- **Built-in providers:** adding one with a built-in name, e.g.
  `superserve providers add openai https://gateway.example/v1`, sends that
  provider's requests through another address, such as a proxy.
- **Remove:** `superserve providers remove <name>` removes a custom provider
  and its key, or puts a built-in one back to its usual address.

- **Keys:** they're saved in `~/.config/superserve/keys.json` (custom provider
  settings too), which only you can read, and are only ever sent to their own provider. `superserve keys`
  shows the first and last few characters, never the whole key. A key in the
  environment is used instead of a saved one.
- **Cost:** cloud models are billed by the provider, per token.
- **What stays local:** your chats and files stay on your machine, apart from
  what the conversation sends to the provider (your messages, the files the
  agent reads, and command output).
- **Images:** OpenAI, Anthropic, Gemini and xAI models see references
  themselves; for the others the local `vision_model` describes them. A cloud
  model works for that too, e.g. `superserve config set vision_model
  openai/gpt-5-mini`.
- **Helpers:** accelerated generation's helpers keep running locally unless
  `helper_model` is set to a cloud model.
- **Ollama:** it isn't needed for the cloud model itself, only for local helpers
  and image reading.

## Context window

The **context window** is how much text the model can keep in view at once:
SuperServe's instructions and tool descriptions (about 650 tokens), the whole
conversation, and every file or command output the agent has looked at. When
it is full, Ollama silently drops the oldest part, and the model forgets the
start of the chat.

Ollama's default is only 4,096 tokens. SuperServe starts Ollama with
**49,152** instead, the largest window that keeps ornith:9b entirely on an
8 GB GPU. A model that reasons before it answers (like ornith) needs
the room: its thinking and its reply share the window with the conversation.
The full-screen chat's context meter shows how much is in use. A bigger window
needs more memory, so more of the model may spill from the GPU to the CPU,
which is slower. Measured on this machine (8 GB GPU):

| window  | ornith:9b memory | on GPU |
|---------|------------------|--------|
| 16,384  | 5.8 GB           | 100%   |
| 32,768  | 6.3 GB           | 100%   |
| 40,960  | 6.6 GB           | 100%   |
| 49,152  | 6.9 GB           | 100%   |
| 57,344  | 7.8 GB           | 88%    |
| 65,536  | 8.3 GB           | 82%    |
| 131,072 | 11.1 GB          | 61%    |

When a reply is cut off because the window is full, SuperServe shortens old
tool output in the chat (pages, files, command output) and tries once more; if
there's nothing left to shorten, it tells you to start a new chat (Ctrl+L).

The previous default model, for comparison:

| window | 14b speed | 14b on GPU | 7b speed | 7b on GPU |
|--------|-----------|------------|----------|-----------|
| 4,096  | 11.7 tok/s | 88%       | 70.0 tok/s | 100%    |
| 8,192  | 10.4 tok/s | 62%       | 69.7 tok/s | 100%    |
| 16,384 | 8.6 tok/s  | 55%       | 64.5 tok/s | 100%    |

Change it with `superserve config set context_length 8k` (anything from 2k
to 128k), then restart the server with `superserve down && superserve up`.
`superserve doctor` tells you if the running server doesn't match the setting.
If you set `OLLAMA_CONTEXT_LENGTH` yourself, that wins. If Ollama runs as a
system service, set the window there instead, since SuperServe only controls
the server it starts.

## How pi integration works

pi accepts **OpenAI-compatible endpoints** through its `models.json` file
(`~/.pi/agent/models.json`). SuperServe's `pi install` command writes this
config:

```json
{
  "providers": {
    "ollama": {
      "baseUrl": "http://localhost:11435/v1",
      "api": "openai-completions",
      "apiKey": "ollama",
      "models": [
        { "id": "qwen2.5-coder:7b", "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 } }
      ]
    }
  }
}
```

Note the `baseUrl` points at the **SuperServe proxy on port 11435**, not Ollama
directly. The proxy rewrites inline tool calls so pi can run commands and read
files. All costs are declared **0**, making it genuinely zero-cost. The dummy
API key `ollama` is required by pi but ignored by Ollama.

## Development

```bash
python3 -m venv .venv && .venv/bin/pip install -e . pytest
.venv/bin/python -m pytest tests/
```

The full-screen chat uses [Textual](https://github.com/Textualize/textual); the
inline chat and other output use [rich](https://github.com/Textualize/rich) and
[prompt_toolkit](https://github.com/prompt-toolkit/python-prompt-toolkit).
`bin/superserve` runs itself with `.venv`'s Python when that exists, so the
`superserve` command on your `PATH` always has them.
