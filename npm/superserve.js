#!/usr/bin/env node
// npm launcher for SuperServe, which is written in Python.
//
// On first run (and after an upgrade) it makes a private Python environment in
// ~/.local/share/superserve/venv and installs the Python package that ships
// inside this npm package. After that it just runs it.
"use strict";

const { spawnSync } = require("child_process");
const crypto = require("crypto");
const fs = require("fs");
const os = require("os");
const path = require("path");

const pkgRoot = path.resolve(__dirname, "..");
const version = require(path.join(pkgRoot, "package.json")).version;
const isWin = process.platform === "win32";

const dataHome = process.env.XDG_DATA_HOME || path.join(os.homedir(), ".local", "share");
const venv = process.env.SUPERSERVE_VENV || path.join(dataHome, "superserve", "venv");
const binDir = path.join(venv, isWin ? "Scripts" : "bin");
const venvPython = path.join(binDir, isWin ? "python.exe" : "python");
const entry = path.join(binDir, isWin ? "superserve.exe" : "superserve");
const stamp = path.join(venv, ".superserve-npm-version");

// What's installed is marked with the version and a fingerprint of the
// Python files, so an update reinstalls even when the version number
// didn't change.
function fingerprint() {
  const hash = crypto.createHash("sha1");
  const dir = path.join(pkgRoot, "superserve");
  for (const name of fs.readdirSync(dir).filter((n) => n.endsWith(".py")).sort()) {
    hash.update(name);
    hash.update(fs.readFileSync(path.join(dir, name)));
  }
  hash.update(fs.readFileSync(path.join(pkgRoot, "pyproject.toml")));
  return `${version} ${hash.digest("hex").slice(0, 12)}`;
}
const wanted = fingerprint();

function fail(msg) {
  process.stderr.write(`superserve: ${msg}\n`);
  process.exit(1);
}

function findPython() {
  const candidates = process.env.SUPERSERVE_PYTHON
    ? [process.env.SUPERSERVE_PYTHON]
    : ["python3.13", "python3.12", "python3.11", "python3.10", "python3.9", "python3", "python"];
  for (const cmd of candidates) {
    const r = spawnSync(cmd, ["-c", "import sys, venv; print(sys.version_info >= (3, 9))"],
                        { encoding: "utf8" });
    if (r.status === 0 && r.stdout.trim() === "True") return cmd;
  }
  return null;
}

function run(cmd, args, quiet) {
  const r = spawnSync(cmd, args, { stdio: quiet ? ["ignore", "ignore", "inherit"] : "inherit" });
  return r.status === 0;
}

function setUp() {
  const python = findPython();
  if (!python) {
    fail("SuperServe needs Python 3.9 or newer (with the venv module).\n" +
         (process.platform === "darwin"
           ? "  Install it (`xcode-select --install` or `brew install python`), or point\n"
           : "  Install it (e.g. `sudo apt install python3 python3-venv`), or point\n") +
         "  SUPERSERVE_PYTHON at a python3 binary, then run superserve again.");
  }
  process.stderr.write(fs.existsSync(venvPython)
    ? `Updating SuperServe's Python environment (${version})…\n`
    : `Setting up SuperServe ${version} (first run only)…\n`);
  if (!fs.existsSync(venvPython)) {
    fs.mkdirSync(path.dirname(venv), { recursive: true });
    if (!run(python, ["-m", "venv", venv])) {
      fail(`couldn't create a Python environment in ${venv}.\n` +
           (process.platform === "darwin"
             ? "  Try another Python: brew install python, then run superserve again."
             : "  On Debian/Ubuntu: sudo apt install python3-venv"));
    }
  }
  run(venvPython, ["-m", "pip", "install", "--quiet", "--disable-pip-version-check",
                   "--upgrade", "pip"], true);
  if (!run(venvPython, ["-m", "pip", "install", "--quiet", "--disable-pip-version-check",
                        "--upgrade", pkgRoot])) {
    fail("installing SuperServe's Python package failed (see the error above).");
  }
  const first = installed === null;
  fs.writeFileSync(stamp, wanted + "\n");
  process.stderr.write(first ? "Done. Run `superserve setup` once to download Ollama and its models.\n\n"
                             : "Done.\n\n");
}

let installed = null;
try { installed = fs.readFileSync(stamp, "utf8").trim(); } catch (_) { /* first run */ }
if (installed !== wanted || !fs.existsSync(entry)) setUp();

const r = spawnSync(entry, process.argv.slice(2), { stdio: "inherit" });
if (r.error) fail(r.error.message);
process.exit(r.status === null ? 1 : r.status);
