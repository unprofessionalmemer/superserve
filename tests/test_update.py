"""superserve update."""
import json
import subprocess
from unittest import mock

import pytest

from superserve import cli, update


def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


@pytest.fixture
def clones(tmp_path, monkeypatch):
    """A remote, the installed clone, and another clone to push changes from."""
    for k, v in (("GIT_AUTHOR_NAME", "t"), ("GIT_AUTHOR_EMAIL", "t@example.invalid"),
                 ("GIT_COMMITTER_NAME", "t"), ("GIT_COMMITTER_EMAIL", "t@example.invalid")):
        monkeypatch.setenv(k, v)
    remote = tmp_path / "remote.git"
    git(tmp_path, "init", "--quiet", "--bare", "-b", "main", str(remote))
    work = tmp_path / "work"
    git(tmp_path, "clone", "--quiet", str(remote), str(work))
    (work / "a.py").write_text("one\n")
    (work / "pyproject.toml").write_text("[project]\n")
    git(work, "add", ".")
    git(work, "commit", "--quiet", "-m", "first")
    git(work, "push", "--quiet", "origin", "HEAD:main")
    installed = tmp_path / "installed"
    git(tmp_path, "clone", "--quiet", str(remote), str(installed))
    return work, installed


def push(work, name, text, message):
    (work / name).write_text(text)
    git(work, "add", name)
    git(work, "commit", "--quiet", "-m", message)
    git(work, "push", "--quiet", "origin", "HEAD:main")


def test_an_up_to_date_clone_is_left_alone(clones):
    _work, installed = clones
    status = update.Source(installed).status()
    assert status["behind"] == 0 and status["changes"] == []


def test_a_clone_moves_forward_and_lists_the_changes(clones):
    work, installed = clones
    push(work, "a.py", "two\n", "Make a better")
    push(work, "b.py", "new\n", "Add b")
    source = update.Source(installed)
    status = source.status()
    assert status["behind"] == 2
    assert [line.split(" ", 1)[1] for line in status["changes"]] == ["Add b", "Make a better"]
    said = []
    with mock.patch.object(update, "_run", wraps=update._run) as run:
        source.update(status, said.append)
    assert (installed / "a.py").read_text() == "two\n" and (installed / "b.py").exists()
    assert not any("pip" in " ".join(c.args[0]) for c in run.call_args_list)  # deps unchanged
    assert said == []


def test_new_dependencies_are_installed(clones):
    work, installed = clones
    push(work, "pyproject.toml", "[project]\ndependencies = ['x']\n", "Need x")
    source = update.Source(installed)
    calls = []
    real = update._run

    def fake(cmd, **kw):
        if "pip" in cmd:
            calls.append(cmd)
            return 0, "", ""
        return real(cmd, **kw)

    with mock.patch.object(update, "_run", fake), \
            mock.patch.object(update.sys, "base_prefix", "/not-the-venv"):
        source.update(source.status(), lambda t: None)
    assert calls and calls[0][-2:] == ["-e", str(installed)]


def test_local_changes_in_the_way_are_explained(clones):
    work, installed = clones
    push(work, "a.py", "two\n", "Change a")
    (installed / "a.py").write_text("mine\n")
    source = update.Source(installed)
    with pytest.raises(update.UpdateError, match="uncommitted changes"):
        source.update(source.status(), lambda t: None)
    assert (installed / "a.py").read_text() == "mine\n"  # nothing lost


def test_a_clone_with_its_own_commits_isnt_touched(clones):
    work, installed = clones
    push(work, "a.py", "two\n", "Upstream")
    (installed / "c.py").write_text("mine\n")
    git(installed, "add", "c.py")
    git(installed, "commit", "--quiet", "-m", "Local")
    source = update.Source(installed)
    with pytest.raises(update.UpdateError, match="merge or rebase"):
        source.update(source.status(), lambda t: None)


def test_npm_install_runs_again_when_github_has_something_newer():
    ls = json.dumps({"dependencies": {"superserve": {
        "resolved": "git+ssh://git@github.com/unprofessionalmemer/superserve.git#aaaa111"}}})
    ran = []

    def fake(cmd, cwd=None, show=False, timeout=600):
        ran.append(cmd)
        if cmd[:2] == ["npm", "ls"]:
            return 0, ls, ""
        if cmd[:2] == ["git", "ls-remote"]:
            return 0, "bbbb222\tHEAD", ""
        if cmd[:2] == ["npm", "prefix"]:
            return 0, "/nonexistent", ""
        return 0, "", ""

    with mock.patch.object(update, "_run", fake), \
            mock.patch.object(update.shutil, "which", return_value="/usr/bin/npm"):
        npm = update.Npm()
        status = npm.status()
        assert status["behind"] and status["current"] == "aaaa111"
        npm.update(status, lambda t: None)
    assert ["npm", "install", "-g", "github:unprofessionalmemer/superserve"] in ran


def test_pip_reinstalls_from_where_it_came_from():
    origin = {"url": "ssh://git@github.com/unprofessionalmemer/superserve",
              "vcs_info": {"vcs": "git", "commit_id": "aaaa111"}}
    ran = []

    def fake(cmd, cwd=None, show=False, timeout=600):
        ran.append(cmd)
        if cmd[:2] == ["git", "ls-remote"]:
            return 0, "bbbb222\tHEAD", ""
        if "-c" in cmd:
            return 0, "rich>=13\ntextual>=1.0", ""
        return 0, "", ""

    dist = mock.Mock()
    dist.read_text.return_value = json.dumps(origin)
    with mock.patch("importlib.metadata.distribution", return_value=dist), \
            mock.patch.object(update, "_run", fake):
        pip = update.Pip()
        status = pip.status()
        pip.update(status, lambda t: None)
    assert ran[0] == ["git", "ls-remote", origin["url"], "HEAD"]
    install = ran[1]
    assert "--force-reinstall" in install
    assert install[-1] == "git+ssh://git@github.com/unprofessionalmemer/superserve"
    assert ran[-1][-2:] == ["rich>=13", "textual>=1.0"]


def test_how_installed(tmp_path, monkeypatch):
    assert update.how_installed() == "source"  # this checkout
    monkeypatch.setattr(update, "package_root", lambda: tmp_path)
    monkeypatch.setenv("SUPERSERVE_VENV", str(tmp_path / "venv"))
    monkeypatch.setattr(update.sys, "prefix", str(tmp_path / "venv"))
    assert update.how_installed() == "npm"
    monkeypatch.setattr(update.sys, "prefix", "/usr")
    assert update.how_installed() == "pip"


class _Fake:
    name = "pip"

    def __init__(self, status):
        self._status, self.updated = status, False

    def status(self):
        return self._status

    def update(self, status, say):
        self.updated = True


def test_update_command(capsys):
    fake = _Fake({"current": "a" * 40, "latest": "b" * 40, "behind": 1, "ahead": 0,
                  "changes": []})
    with mock.patch.object(update, "updater", return_value=fake), \
            mock.patch.object(cli, "is_proxy_running", return_value=False):
        cli.main(["update", "--check"])
        assert not fake.updated and "aaaaaaa → bbbbbbb" in capsys.readouterr().out
        cli.main(["update"])
    assert fake.updated and "updated to bbbbbbb" in capsys.readouterr().out
    fake = _Fake({"current": "a" * 40, "latest": "a" * 40, "behind": 0, "ahead": 0,
                  "changes": []})
    with mock.patch.object(update, "updater", return_value=fake):
        cli.main(["update"])
    assert not fake.updated and "up to date" in capsys.readouterr().out
