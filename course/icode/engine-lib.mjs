// Keeps the engine checkout on the commit pinned in icode/engine.json (unit-tested in icode/engine-lib.test.mjs).
// `npm run setup` moves the checkout to the pin; every other command checks it first and moves it the same way.
// Learner code and progress live in course/.workshop, outside the engine checkout, so moving the engine never touches them.
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";

export const GIT_MISSING = "git is not installed or not on PATH";

export function run(cmd, args, cwd) {
  const result = spawnSync(cmd, args, { cwd, stdio: "inherit", shell: false });
  if (result.error) throw result.error;
  if (result.status !== 0) throw new Error(`${cmd} ${args.join(" ")} exited ${result.status}`);
}

// Runs git with its error output shown and kept on the thrown error, so a failure can name its cause.
export function runGit(cmd, args, cwd) {
  const result = spawnSync(cmd, args, { cwd, stdio: ["ignore", "inherit", "pipe"], encoding: "utf8", shell: false });
  if (result.stderr) process.stderr.write(result.stderr);
  if (result.error) throw result.error;
  if (result.status !== 0) throw Object.assign(new Error(`${cmd} ${args.join(" ")} exited ${result.status}`), { stderr: result.stderr });
}

/** Reads icode/engine.json and checks it, so only a full commit hash and a repository URL or path reach git. */
export function readPin(file) {
  let pin;
  try {
    pin = JSON.parse(readFileSync(file, "utf8"));
  } catch (error) {
    throw new Error(`${file} cannot be read as JSON: ${error.message}`);
  }
  if (typeof pin?.commit !== "string" || !/^[0-9a-f]{40}$/.test(pin.commit))
    throw new Error(`${file}: "commit" must be a full 40-character lowercase commit hash.`);
  if (typeof pin.repository !== "string" || pin.repository === "" || pin.repository.startsWith("-"))
    throw new Error(`${file}: "repository" must be a git URL or path that does not start with "-".`);
  return pin;
}

export function gitAvailable() {
  return !spawnSync("git", ["--version"], { stdio: "ignore" }).error;
}

/** The commit the engine checkout is on, or null when there is no checkout (or git cannot run). */
export function engineHead(engine) {
  if (!existsSync(join(engine, ".git"))) return null;
  const result = spawnSync("git", ["rev-parse", "HEAD"], { cwd: engine, encoding: "utf8" });
  return result.status === 0 ? result.stdout.trim() : null;
}

/** The pinned commit the engine's dependencies were last installed for, or null. */
export function installedCommit(engine) {
  const marker = join(engine, "node_modules", ".icode-installed-commit");
  return existsSync(marker) ? readFileSync(marker, "utf8").trim() : null;
}

/** True when tracked files in the engine checkout differ from its commit. */
export function hasLocalChanges(engine) {
  const result = spawnSync("git", ["status", "--porcelain", "--untracked-files=no"], { cwd: engine, encoding: "utf8" });
  return result.status !== 0 || result.stdout.trim() !== "";
}

function hasCommit(engine, commit) {
  return spawnSync("git", ["cat-file", "-e", `${commit}^{commit}`], { cwd: engine, stdio: "ignore" }).status === 0;
}

// Names the cause of a failed git step from git's error output.
function gitFailure(action, error) {
  if (error.code === "ENOENT") return new Error(`${action} failed: ${GIT_MISSING}`);
  const text = `${error.stderr ?? ""}\n${error.message}`;
  let why;
  if (/would be overwritten by checkout|untracked working tree files/i.test(text))
    why = "untracked files in the engine folder are in the way (git lists them above); move them out of the engine folder";
  else if (/could not resolve host|unable to access|failed to connect|could not connect|connection (refused|timed out|reset)|network is unreachable|proxy/i.test(text))
    why = "the engine repository cannot be reached (offline, or a network or proxy problem)";
  else if (/not our ref|couldn't find remote ref|no such remote ref|does not appear to be a git repository|repository .*(not found|does not exist)|reference is not a tree/i.test(text))
    why = "the pinned commit or the engine repository cannot be found";
  else why = (error.stderr ?? "").trim().split("\n").filter(Boolean).pop() || error.message;
  return new Error(`${action} failed: ${why}`);
}

function gitStep(action, step) {
  try {
    step();
  } catch (error) {
    throw gitFailure(action, error);
  }
}

export const FIRST_CLONE = "Fetching the Icode engine (first run)…";

/**
 * Clones the engine when it is missing, with one line saying so, then checks out the pinned commit, fetching it only
 * when it is not local.
 */
export function checkoutPin(engine, pin, root, exec = runGit, log = console.error) {
  if (!existsSync(join(engine, ".git"))) {
    log(FIRST_CLONE);
    mkdirSync(dirname(engine), { recursive: true });
    gitStep("Cloning the engine", () => exec("git", ["clone", "--no-checkout", pin.repository, engine], root));
  }
  const head = engineHead(engine);
  if (head !== pin.commit || !existsSync(join(engine, "package.json"))) {
    if (head !== pin.commit && !hasCommit(engine, pin.commit))
      gitStep("Fetching the pinned commit", () => exec("git", ["fetch", "--quiet", "origin", pin.commit], engine));
    gitStep("Checking out the pinned commit", () => exec("git", ["checkout", "--quiet", "--detach", pin.commit], engine));
  }
}

// Installs the engine's dependencies with the pnpm version the engine declares.
// Corepack is used when present; Node.js releases without Corepack use npx instead.
export function installEngine(engine, exec = run) {
  const declared = JSON.parse(readFileSync(join(engine, "package.json"), "utf8")).packageManager || "pnpm";
  const pnpm = declared.split("+")[0];
  const win = process.platform === "win32";
  const has = (tool) => spawnSync(win ? "cmd.exe" : tool, win ? ["/d", "/s", "/c", `${tool} --version`] : ["--version"], { stdio: "ignore" }).status === 0;
  const args = has("corepack") ? ["corepack", "pnpm"] : ["npx", "--yes", pnpm];
  args.push("install", "--frozen-lockfile");
  if (win) exec("cmd.exe", ["/d", "/s", "/c", args.join(" ")], engine);
  else exec(args[0], args.slice(1), engine);
}

// The engine is reinstalled whenever the pinned commit differs from the one last installed. A checkout from
// ICODE_ENGINE_DIR (external) is installed only when it has no node_modules, and gets no marker.
export function installPinned(engine, pin, external = false, install = installEngine) {
  if (!existsSync(join(engine, "node_modules")) || (!external && installedCommit(engine) !== pin.commit)) {
    try {
      install(engine);
    } catch (error) {
      throw new Error(`Installing the engine's dependencies failed: ${error.message}`);
    }
    if (!external) writeFileSync(join(engine, "node_modules", ".icode-installed-commit"), pin.commit + "\n");
  }
}

/** The steps `npm run setup` runs to put the engine on the pin. */
export function syncEngine(engine, pin, root, log = console.error) {
  checkoutPin(engine, pin, root, runGit, log);
  installPinned(engine, pin);
}

// The next thing to try after a failed setup, from the failing step's message.
function nextStep(message) {
  if (message.includes(GIT_MISSING)) return "Install git, then run `npm run setup` again.";
  if (/cannot be reached/.test(message)) return "Check your network connection or proxy settings, then run `npm run setup` again.";
  if (/untracked files in the engine folder/.test(message)) return "Move the files git lists out of the engine folder, then run `npm run setup` again.";
  if (/cannot be found/.test(message)) return 'Check "repository" and "commit" in icode/engine.json, then run `npm run setup` again.';
  if (/^Installing the engine's dependencies failed/.test(message))
    return "Check that Node.js can reach the npm registry (through your proxy, if you use one), then run `npm run setup` again.";
  return "Fix the cause above, then run `npm run setup` again.";
}

/** A failed setup as plain text: the failing step and its cause, then the next thing to try. Never a stack trace. */
export function setupFailure(error) {
  const message = String((error && typeof error.message === "string" ? error.message : error) ?? "unknown error").trim().replace(/\.$/, "");
  return `Setup failed. ${message}.\nNext: ${nextStep(message)}`;
}

/**
 * Runs `npm run setup`'s engine steps: the pinned checkout and install, or only the install for an ICODE_ENGINE_DIR
 * checkout. Returns the exit code: 0, or 1 after printing setupFailure's message.
 */
export function setupEngine({ engine, pin, root, external = false, log = console.error, sync = syncEngine, install = installPinned }) {
  try {
    if (external) install(engine, pin, true);
    else sync(engine, pin, root, log);
    return 0;
  } catch (error) {
    log(setupFailure(error));
    return 1;
  }
}

/**
 * Checks that the engine checkout is on the pinned commit, with its dependencies installed for it, before a command
 * runs it, and runs the setup steps when it is not. Returns "external" (ICODE_ENGINE_DIR is set), "pinned", "skipped"
 * (ICODE_SKIP_ENGINE_CHECK=1) or "updated"; throws with the cause and the next step when the engine cannot be moved.
 * Local changes in the checkout are never discarded.
 */
export function ensureEnginePinned({ engine, pin, env = process.env, log = console.error, update }) {
  if (env.ICODE_ENGINE_DIR) return "external";
  const head = engineHead(engine);
  const onPin = head === pin.commit && existsSync(join(engine, "package.json"));
  if (onPin && installedCommit(engine) === pin.commit) return "pinned";
  const short = pin.commit.slice(0, 7);
  const skip = env.ICODE_SKIP_ENGINE_CHECK === "1";
  if (!head && !gitAvailable()) {
    if (skip) {
      log(`Warning: ${GIT_MISSING}, so the engine in ${engine} is not checked against ${short} (pinned in icode/engine.json). ICODE_SKIP_ENGINE_CHECK=1 is set, so it runs as it is.`);
      return "skipped";
    }
    throw new Error(`${GIT_MISSING}, so the engine in ${engine} cannot be checked against or moved to ${short} (pinned in icode/engine.json). Install git, then run \`npm run setup\`, or set ICODE_SKIP_ENGINE_CHECK=1 to run the engine you have.`);
  }
  const found = onPin ? `is on ${short} without its dependencies installed` : head ? `is on ${head.slice(0, 7)}, not ${short}` : `is missing, not on ${short}`;
  if (skip) {
    log(`Warning: the engine in ${engine} ${found} (pinned in icode/engine.json). ICODE_SKIP_ENGINE_CHECK=1 is set, so it runs as it is; \`npm run setup\` moves it to the pin.`);
    return "skipped";
  }
  if (head && !onPin && hasLocalChanges(engine))
    throw new Error(`The engine in ${engine} ${found} (pinned in icode/engine.json) and has local changes, so it is left as it is. Keep or stash those changes, then run \`npm run setup\`.`);
  log(onPin ? `Installing the engine's dependencies for ${short} (pinned in icode/engine.json)…` : `Updating the engine to ${short} (pinned in icode/engine.json)…`);
  try {
    update();
  } catch (error) {
    throw new Error(`Could not update the engine to ${short} (pinned in icode/engine.json). ${error.message}. Fix that, then run \`npm run setup\`, or set ICODE_SKIP_ENGINE_CHECK=1 to run the engine you have.`);
  }
  return "updated";
}
