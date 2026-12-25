// The course's Python environment: a virtual environment in course/.venv, made by `npm run setup` and checked by
// `npm run doctor`. The workshop's Python adapter runs `python3 -m pytest`, so the environment's `bin` folder (`Scripts` on
// Windows) goes first on PATH for every course command (run.mjs, acceptance.mjs).
//
//   node icode/python-env.mjs setup    create .venv and install the pinned packages (the track's `setup` script)
//   node icode/python-env.mjs doctor   check Python, the packages and Ollama (the track's `doctor` script)
import { spawnSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { delimiter, dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

export const MIN_PYTHON = [3, 11];
export const OLLAMA_URL = "http://127.0.0.1:11434";
export const DEFAULT_MODEL = "llama3.2";
const PYTHON_DOWNLOAD = "https://www.python.org/downloads/";

const here = dirname(fileURLToPath(import.meta.url));
export const courseRoot = resolve(here, "..");
export const repoRoot = resolve(courseRoot, "..");

/** The virtual environment's folder of executables. */
export const venvBin = (root = courseRoot) => join(root, ".venv", process.platform === "win32" ? "Scripts" : "bin");
export const venvPython = (root = courseRoot) => join(venvBin(root), process.platform === "win32" ? "python.exe" : "python");

/** Put the virtual environment first on `env.PATH` (when it exists), so `python3` and `pytest` are the course's own. */
export function useCourseVenv(root = courseRoot, env = process.env) {
  if (existsSync(venvPython(root))) {
    env.PATH = venvBin(root) + delimiter + (env.PATH ?? "");
    env.VIRTUAL_ENV = join(root, ".venv");
  }
  return env;
}

/** `[3, 12]` from "Python 3.12.4", or null. */
export function parseVersion(text) {
  const match = /(\d+)\.(\d+)(?:\.(\d+))?/.exec(text);
  return match ? [Number(match[1]), Number(match[2]), Number(match[3] ?? 0)] : null;
}
/** True when `version` is `minimum` or later, compared as numbers (3.9 is older than 3.11). */
export function atLeast(version, minimum = MIN_PYTHON) {
  for (let i = 0; i < minimum.length; i++) {
    if ((version[i] ?? 0) !== minimum[i]) return (version[i] ?? 0) > minimum[i];
  }
  return true;
}

function run(command, args, options = {}) {
  return spawnSync(command, args, { encoding: "utf8", ...options });
}

/** A Python 3.11 or later on PATH: PYTHON, python3, python. Returns {command, version} or null. */
export function findPython(candidates = [process.env.PYTHON, "python3", "python"].filter(Boolean)) {
  for (const command of candidates) {
    const result = run(command, ["--version"]);
    const version = result.status === 0 ? parseVersion(result.stdout + result.stderr) : null;
    if (version && atLeast(version)) return { command, version };
  }
  return null;
}

function setup() {
  const found = findPython();
  if (!found) {
    console.error(`Python ${MIN_PYTHON.join(".")} or later is not on your PATH. Install it from ${PYTHON_DOWNLOAD}, then run \`npm run setup\` again.`);
    return 1;
  }
  console.log(`Using Python ${found.version.join(".")} (${found.command}).`);
  if (!existsSync(venvPython())) {
    console.log("Creating the virtual environment in course/.venv ...");
    if (run(found.command, ["-m", "venv", join(courseRoot, ".venv")], { stdio: "inherit" }).status !== 0) {
      console.error("Could not create the virtual environment. On Debian and Ubuntu, install the python3-venv package first.");
      return 1;
    }
  }
  const python = venvPython();
  console.log("Installing the pinned packages from requirements.lock ...");
  const steps = [
    ["-m", "pip", "install", "--disable-pip-version-check", "-r", join(repoRoot, "requirements.lock")],
    ["-m", "pip", "install", "--disable-pip-version-check", "--no-deps", "-e", repoRoot],
  ];
  for (const args of steps) {
    if (run(python, args, { stdio: "inherit" }).status !== 0) {
      console.error("Installing the Python packages failed. Check your network connection and run `npm run setup` again.");
      return 1;
    }
  }
  console.log("Python environment ready. To try a real model, run `npm run local-model`: it checks Ollama (free) and downloads " + DEFAULT_MODEL + ".");
  return 0;
}

const IMPORT_CHECK = [
  "import importlib.metadata as m, course_support, langchain, langgraph, langchain_ollama, pytest",
  "print(' '.join(f'{n}={m.version(n)}' for n in ('langchain', 'langchain-core', 'langgraph', 'langchain-ollama', 'pytest')))",
].join("; ");

async function doctor() {
  let failed = false;
  const python = existsSync(venvPython()) ? venvPython() : null;
  if (!python) {
    console.error("FAIL  There is no virtual environment in course/.venv. Run `npm run setup`.");
    return 1;
  }
  const version = parseVersion(run(python, ["--version"]).stdout);
  if (version && atLeast(version)) console.log(`ok    Python ${version.join(".")} in course/.venv`);
  else {
    console.error(`FAIL  The virtual environment's Python is older than ${MIN_PYTHON.join(".")}. Delete course/.venv and run \`npm run setup\`.`);
    failed = true;
  }
  const imports = run(python, ["-c", IMPORT_CHECK]);
  if (imports.status === 0) console.log(`ok    Packages: ${imports.stdout.trim()}`);
  else {
    console.error("FAIL  The course packages are not installed. Run `npm run setup`.");
    failed = true;
  }
  // Ollama is optional for the tests and needed to try a real model, so its absence is a warning.
  try {
    const response = await fetch(`${OLLAMA_URL}/api/tags`, { signal: AbortSignal.timeout(2000) });
    const models = ((await response.json()).models ?? []).map((model) => model.name);
    if (models.some((name) => name === DEFAULT_MODEL || name === DEFAULT_MODEL + ":latest"))
      console.log(`ok    Ollama is running and has ${DEFAULT_MODEL}`);
    else console.log(`warn  Ollama is running but ${DEFAULT_MODEL} is not downloaded. Run \`npm run local-model\`.`);
  } catch {
    console.log("warn  Ollama does not answer on 127.0.0.1:11434. The tests do not need it. To try a real model, run `npm run local-model`: it starts Ollama, or shows how to install it.");
  }
  return failed ? 1 : 0;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const command = process.argv[2];
  if (command === "setup") process.exitCode = setup();
  else if (command === "doctor") process.exitCode = await doctor();
  else {
    console.error("Usage: node icode/python-env.mjs setup|doctor");
    process.exitCode = 2;
  }
}
