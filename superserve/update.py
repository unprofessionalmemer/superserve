"""`superserve update`: bring SuperServe up to date, however it was installed.

- From source (a git clone, ./install.sh or `pip install -e`): fast-forward
  the clone to its upstream branch, then reinstall into its Python
  environment if the dependencies changed.
- With npm (`npm install -g github:...`): run that install again; the npm
  launcher then refreshes its private Python environment.
- With pip (`pip install git+ssh://...`): reinstall from the same address.

Each first checks whether there is anything new, so an up-to-date copy is
left alone. `--check` only reports.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import config

REPO = "unprofessionalmemer/superserve"
SSH_URL = f"git@github.com:{REPO}.git"
NPM_SPEC = f"github:{REPO}"
PIP_URL = f"git+ssh://git@github.com/{REPO}"


class UpdateError(RuntimeError):
    pass


def package_root():
    return Path(__file__).resolve().parent.parent


def _run(cmd, cwd=None, show=False, timeout=600):
    """(exit code, stdout, stderr). With `show` the output goes to the
    terminal (progress bars and all) and isn't captured."""
    try:
        if show:
            r = subprocess.run(cmd, cwd=cwd, timeout=timeout)
            return r.returncode, "", ""
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout.strip(), r.stderr.strip()
    except FileNotFoundError:
        return 127, "", f"{cmd[0]} isn't installed"
    except subprocess.TimeoutExpired:
        return 124, "", f"{cmd[0]} took too long"


def how_installed():
    """"source", "npm" or "pip"."""
    if (package_root() / ".git").exists():
        return "source"
    venv = os.environ.get("SUPERSERVE_VENV") or str(config.data_dir() / "venv")
    if os.path.realpath(sys.prefix) == os.path.realpath(venv):
        return "npm"
    return "pip"


def _remote_head(url, ref="HEAD"):
    """The commit a remote branch is at, or None if it can't be asked."""
    code, out, _err = _run(["git", "ls-remote", url, ref], timeout=60)
    if code != 0 or not out:
        return None
    return out.split()[0]


def _short(commit):
    return (commit or "?")[:7]


# ---------------------------------------------------------------------------
# Each way of installing
# ---------------------------------------------------------------------------

class Source:
    """A git clone."""
    name = "source"

    def __init__(self, root=None):
        self.root = Path(root or package_root())

    def git(self, *args, timeout=120):
        return _run(["git", *args], cwd=self.root, timeout=timeout)

    def status(self):
        """{current, latest, behind, ahead, changes: [lines], upstream}."""
        code, upstream, _ = self.git("rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}")
        if code != 0:
            raise UpdateError(f"{self.root} isn't following a remote branch, so there's "
                              "nothing to update from (git branch --set-upstream-to=origin/main)")
        code, _out, err = self.git("fetch", "--quiet", timeout=120)
        if code != 0:
            raise UpdateError(f"couldn't reach the remote: {err.splitlines()[-1] if err else code}")
        _c, current, _ = self.git("rev-parse", "HEAD")
        _c, latest, _ = self.git("rev-parse", "@{u}")
        _c, counts, _ = self.git("rev-list", "--left-right", "--count", "HEAD...@{u}")
        try:
            ahead, behind = (int(n) for n in counts.split())
        except ValueError:
            raise UpdateError(f"couldn't compare with {upstream} (git said {counts!r})") from None
        _c, log, _ = self.git("log", "--oneline", "--no-decorate", "HEAD..@{u}")
        return {"current": current, "latest": latest, "behind": behind, "ahead": ahead,
                "changes": [line for line in log.splitlines() if line], "upstream": upstream}

    def update(self, status, say):
        if status["ahead"]:
            raise UpdateError(f"this copy has {status['ahead']} commit(s) that "
                              f"{status['upstream']} doesn't, so it can't simply move "
                              f"forward; merge or rebase it yourself (cd {self.root})")
        code, _out, err = self.git("merge", "--ff-only", "--quiet", "@{u}")
        if code != 0:
            raise UpdateError("git couldn't update the files"
                              + (f": {err.splitlines()[-1]}" if err else "")
                              + " (uncommitted changes in the way? see git status)")
        _c, changed, _ = self.git("diff", "--name-only", status["current"], status["latest"])
        if "pyproject.toml" in changed.split():
            say("dependencies changed: reinstalling into the Python environment")
            if sys.prefix == sys.base_prefix:
                say(f"not in a virtual environment; run: pip install -e {self.root}")
                return
            code, _o, err = _run([sys.executable, "-m", "pip", "install", "--quiet",
                                  "--disable-pip-version-check", "-e", str(self.root)])
            if code != 0:
                raise UpdateError(f"the files are updated, but reinstalling failed: "
                                  f"{err.splitlines()[-1] if err else code}")


class Npm:
    """`npm install -g github:...`."""
    name = "npm"

    def _installed(self):
        code, out, _ = _run(["npm", "ls", "-g", "superserve", "--json"], timeout=60)
        try:
            resolved = json.loads(out)["dependencies"]["superserve"].get("resolved", "")
        except (ValueError, KeyError, TypeError, AttributeError):
            return None
        return resolved.rsplit("#", 1)[1] if "#" in resolved else None

    def status(self):
        if not shutil.which("npm"):
            raise UpdateError("npm isn't on the PATH; SuperServe was installed with it, so "
                              "it's needed to update")
        current, latest = self._installed(), _remote_head(SSH_URL)
        unknown = current is None or latest is None
        return {"current": current, "latest": latest, "changes": [],
                "behind": 1 if unknown or current != latest else 0, "ahead": 0,
                "unknown": unknown}

    def update(self, status, say):
        code, _o, _e = _run(["npm", "install", "-g", NPM_SPEC], show=True)
        if code != 0:
            raise UpdateError(f"npm install -g {NPM_SPEC} failed (see above)")
        # The new launcher sets up its Python environment on its first run.
        code, prefix, _ = _run(["npm", "prefix", "-g"])
        launcher = Path(prefix) / "bin" / "superserve" if code == 0 else None
        if launcher and launcher.exists():
            _run([str(launcher), "--version"], show=True)


class Pip:
    """`pip install git+ssh://...`."""
    name = "pip"

    def _origin(self):
        """{"url": pip address, "remote": git address, "rev", "commit"} it was
        installed from."""
        from importlib import metadata
        try:
            raw = metadata.distribution("superserve").read_text("direct_url.json")
            info = json.loads(raw or "{}")
        except (metadata.PackageNotFoundError, ValueError):
            info = {}
        vcs = info.get("vcs_info") or {}
        if info.get("url") and vcs.get("vcs") == "git":
            rev = vcs.get("requested_revision")
            return {"url": "git+" + info["url"] + (f"@{rev}" if rev else ""),
                    "remote": info["url"], "rev": rev, "commit": vcs.get("commit_id")}
        if info.get("url"):
            raise UpdateError(f"SuperServe was installed from {info['url']}; update it "
                              "the same way you installed it")
        return {"url": PIP_URL, "remote": SSH_URL, "rev": None, "commit": None}

    def status(self):
        origin = self._origin()
        current, latest = origin["commit"], _remote_head(origin["remote"], origin["rev"] or "HEAD")
        unknown = current is None or latest is None
        return {"current": current, "latest": latest, "changes": [], "url": origin["url"],
                "behind": 1 if unknown or current != latest else 0, "ahead": 0,
                "unknown": unknown}

    def update(self, status, say):
        pip = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check"]
        import site
        if site.ENABLE_USER_SITE and str(package_root()).startswith(site.getusersitepackages()):
            pip.append("--user")
        # The version number doesn't always change, so make pip reinstall.
        code, _o, _e = _run(pip + ["--upgrade", "--force-reinstall", "--no-deps",
                                   status["url"]], show=True)
        if code != 0:
            raise UpdateError("pip couldn't reinstall SuperServe (see above)")
        code, reqs, _ = _run([sys.executable, "-c",
                              "import importlib.metadata as m\n"
                              "print('\\n'.join(r for r in (m.requires('superserve') or [])"
                              " if 'extra ==' not in r))"])
        reqs = [r for r in reqs.splitlines() if r.strip()]
        if code == 0 and reqs:
            _run(pip + ["--quiet"] + reqs, show=True)


METHODS = {"source": Source, "npm": Npm, "pip": Pip}


def updater():
    return METHODS[how_installed()]()
