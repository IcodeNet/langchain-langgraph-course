import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, beforeEach, describe, expect, test } from "vitest";
import { FIRST_CLONE, GIT_MISSING, checkoutPin, engineHead, ensureEnginePinned, installedCommit, installPinned, readPin, setupEngine, setupFailure } from "./engine-lib.mjs";

// A fixture engine repository with two commits, and a checkout of it on the first one with its dependencies installed.
function git(cwd, ...args) {
  const result = spawnSync("git", ["-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false", ...args], { cwd, encoding: "utf8" });
  if (result.status !== 0) throw new Error(`git ${args.join(" ")}: ${result.stderr}`);
  return result.stdout.trim();
}
const quiet = (cmd, args, cwd) => {
  const result = spawnSync(cmd, args, { cwd, encoding: "utf8" });
  if (result.error) throw result.error;
  if (result.status !== 0) throw Object.assign(new Error(`${cmd} ${args.join(" ")} exited ${result.status}`), { stderr: result.stderr });
};
let installs;
const fakeInstall = (engine) => {
  installs++;
  mkdirSync(join(engine, "node_modules"), { recursive: true });
};

let dir, origin, engine, first, second, pin, lines;
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "engine-pin-"));
  origin = join(dir, "origin");
  engine = join(dir, "course", ".icode", "engine");
  git(dir, "init", "--quiet", origin);
  writeFileSync(join(origin, "package.json"), '{"name":"engine","version":"1.0.0"}\n');
  git(origin, "add", "package.json");
  git(origin, "commit", "--quiet", "-m", "first");
  first = git(origin, "rev-parse", "HEAD");
  writeFileSync(join(origin, "package.json"), '{"name":"engine","version":"1.0.1"}\n');
  writeFileSync(join(origin, "cli.mjs"), "export {};\n");
  git(origin, "add", "package.json", "cli.mjs");
  git(origin, "commit", "--quiet", "-m", "second");
  second = git(origin, "rev-parse", "HEAD");
  checkoutPin(engine, { repository: origin, commit: first }, dir, quiet, () => {});
  installs = 0;
  installPinned(engine, { commit: first }, false, fakeInstall);
  pin = { repository: origin, commit: second };
  lines = [];
  installs = 0;
});
afterEach(() => rmSync(dir, { recursive: true, force: true }));

const sync = () => {
  checkoutPin(engine, pin, dir, quiet, (line) => lines.push(line));
  installPinned(engine, pin, false, fakeInstall);
};
const check = (env = {}, update = sync) => ensureEnginePinned({ engine, pin, env, log: (line) => lines.push(line), update });

describe("engine pin check", () => {
  test("an engine on the pin with its dependencies installed runs without an update", () => {
    pin = { repository: origin, commit: first };
    let updates = 0;
    expect(check({}, () => updates++)).toBe("pinned");
    expect(updates).toBe(0);
    expect(lines).toEqual([]);
  });

  test("an engine on another commit moves to the pin and reinstalls, with one line saying so", () => {
    expect(check()).toBe("updated");
    expect(engineHead(engine)).toBe(second);
    expect(installedCommit(engine)).toBe(second);
    expect(installs).toBe(1);
    expect(lines).toEqual([`Updating the engine to ${second.slice(0, 7)} (pinned in icode/engine.json)…`]);
  });

  test("an engine on the pin with dependencies installed for another commit is reinstalled", () => {
    pin = { repository: origin, commit: first };
    writeFileSync(join(engine, "node_modules", ".icode-installed-commit"), second + "\n");
    expect(check()).toBe("updated");
    expect(installs).toBe(1);
    expect(installedCommit(engine)).toBe(first);
    expect(lines).toEqual([`Installing the engine's dependencies for ${first.slice(0, 7)} (pinned in icode/engine.json)…`]);
  });

  test("an engine on the pin without node_modules is installed", () => {
    pin = { repository: origin, commit: first };
    rmSync(join(engine, "node_modules"), { recursive: true, force: true });
    expect(check()).toBe("updated");
    expect(installs).toBe(1);
    expect(installedCommit(engine)).toBe(first);
  });

  test("a missing engine is cloned at the pin", () => {
    rmSync(engine, { recursive: true, force: true });
    expect(engineHead(engine)).toBeNull();
    expect(check()).toBe("updated");
    expect(engineHead(engine)).toBe(second);
  });

  test("a pinned commit that is already local is checked out without a fetch", () => {
    git(engine, "fetch", "--quiet", "origin", second);
    rmSync(origin, { recursive: true, force: true });
    expect(check()).toBe("updated");
    expect(engineHead(engine)).toBe(second);
  });

  test("a commit the repository does not have stops with the cause and the setup command", () => {
    pin = { repository: origin, commit: "0".repeat(40) };
    expect(() => check()).toThrow(/Could not update the engine to 0000000 .*Fetching the pinned commit failed: the pinned commit or the engine repository cannot be found.*run `npm run setup`/);
    expect(engineHead(engine)).toBe(first);
  });

  test("untracked files in the way stop the update, are kept, and are named as the cause", () => {
    writeFileSync(join(engine, "cli.mjs"), "// my notes\n");
    expect(() => check()).toThrow(/Checking out the pinned commit failed: untracked files in the engine folder are in the way.*run `npm run setup`/);
    expect(engineHead(engine)).toBe(first);
    expect(readFileSync(join(engine, "cli.mjs"), "utf8")).toBe("// my notes\n");
  });

  test("local changes in the engine stop the update and are kept", () => {
    writeFileSync(join(engine, "package.json"), '{"name":"engine","version":"local"}\n');
    let updates = 0;
    expect(() => check({}, () => updates++)).toThrow(/has local changes.*run `npm run setup`/);
    expect(updates).toBe(0);
    expect(engineHead(engine)).toBe(first);
    expect(git(engine, "status", "--porcelain", "--untracked-files=no")).toBe("M package.json");
  });

  test("without git on PATH the check says so, before any update line", () => {
    const path = process.env.PATH;
    process.env.PATH = join(dir, "no-tools");
    try {
      let updates = 0;
      expect(() => check({}, () => updates++)).toThrow(new RegExp(`^${GIT_MISSING}.*npm run setup`));
      expect(updates).toBe(0);
      expect(lines).toEqual([]);
      expect(check({ ICODE_SKIP_ENGINE_CHECK: "1" }, () => updates++)).toBe("skipped");
      expect(lines).toHaveLength(1);
      expect(lines[0]).toMatch(new RegExp(`^Warning: ${GIT_MISSING}`));
    } finally {
      process.env.PATH = path;
    }
  });

  test("ICODE_SKIP_ENGINE_CHECK=1 warns and runs the engine as it is", () => {
    let updates = 0;
    expect(check({ ICODE_SKIP_ENGINE_CHECK: "1" }, () => updates++)).toBe("skipped");
    expect(updates).toBe(0);
    expect(engineHead(engine)).toBe(first);
    expect(lines).toHaveLength(1);
    expect(lines[0]).toMatch(new RegExp(`is on ${first.slice(0, 7)}, not ${second.slice(0, 7)} \\(pinned in icode/engine.json\\)\\..*npm run setup`));
  });

  test("the skip warning and the local-changes message have no stray comma before the pin", () => {
    check({ ICODE_SKIP_ENGINE_CHECK: "1" });
    expect(lines[0]).toBe(
      `Warning: the engine in ${engine} is on ${first.slice(0, 7)}, not ${second.slice(0, 7)} (pinned in icode/engine.json). ICODE_SKIP_ENGINE_CHECK=1 is set, so it runs as it is; \`npm run setup\` moves it to the pin.`,
    );
    rmSync(engine, { recursive: true, force: true });
    lines = [];
    check({ ICODE_SKIP_ENGINE_CHECK: "1" });
    expect(lines[0]).toContain(`is missing, not on ${second.slice(0, 7)} (pinned in icode/engine.json).`);
    expect(lines[0]).not.toMatch(/, \(/);
  });

  test("an ICODE_ENGINE_DIR checkout is not checked", () => {
    let updates = 0;
    expect(check({ ICODE_ENGINE_DIR: engine }, () => updates++)).toBe("external");
    expect(updates).toBe(0);
  });
});

describe("engine.json", () => {
  const write = (value) => {
    const file = join(dir, "engine.json");
    writeFileSync(file, typeof value === "string" ? value : JSON.stringify(value));
    return file;
  };

  test("a full commit hash and a repository are accepted", () => {
    expect(readPin(write({ repository: origin, commit: second }))).toEqual({ repository: origin, commit: second });
  });

  test.each([
    ["a missing commit", { repository: "https://example.invalid/engine.git" }],
    ["a short commit", { repository: "https://example.invalid/engine.git", commit: "35ace53" }],
    ["an option as the commit", { repository: "https://example.invalid/engine.git", commit: "--upload-pack=touch" }],
  ])("%s stops with a clear message", (_, value) => {
    expect(() => readPin(write(value))).toThrow(/"commit" must be a full 40-character lowercase commit hash/);
  });

  test("an option as the repository stops with a clear message", () => {
    expect(() => readPin(write({ repository: "--upload-pack=touch", commit: second }))).toThrow(/"repository" must be a git URL or path/);
  });

  test("a file that is not JSON stops with a clear message", () => {
    expect(() => readPin(write("{"))).toThrow(/cannot be read as JSON/);
    expect(existsSync(join(dir, "engine.json"))).toBe(true);
  });
});

describe("first clone", () => {
  test("cloning a missing engine prints one line first, and an existing checkout prints nothing", () => {
    rmSync(engine, { recursive: true, force: true });
    const seen = [];
    checkoutPin(engine, pin, dir, quiet, (line) => seen.push(line));
    expect(seen).toEqual([FIRST_CLONE]);
    expect(FIRST_CLONE).toBe("Fetching the Icode engine (first run)…");
    expect(engineHead(engine)).toBe(second);
    checkoutPin(engine, { repository: origin, commit: first }, dir, quiet, (line) => seen.push(line));
    expect(seen).toEqual([FIRST_CLONE]);
  });

  test("the pin check on a missing engine says it is updating, then that it is fetching the engine", () => {
    rmSync(engine, { recursive: true, force: true });
    expect(check()).toBe("updated");
    expect(lines).toEqual([`Updating the engine to ${second.slice(0, 7)} (pinned in icode/engine.json)…`, FIRST_CLONE]);
  });
});

describe("a failed setup", () => {
  const failing = (message, extra = {}) => () => {
    throw Object.assign(new Error(message), extra);
  };
  const setup = (sync, options = {}) => {
    const seen = [];
    const code = setupEngine({ engine, pin, root: dir, log: (line) => seen.push(line), sync, ...options });
    return { code, text: seen.join("\n") };
  };

  test("prints the failing step and the next thing to try, with no stack trace, and returns 1", () => {
    const { code, text } = setup(failing(`Cloning the engine failed: ${GIT_MISSING}`));
    expect(code).toBe(1);
    expect(text).toBe(`Setup failed. Cloning the engine failed: ${GIT_MISSING}.\nNext: Install git, then run \`npm run setup\` again.`);
    expect(text).not.toMatch(/\n\s+at /);
  });

  test.each([
    ["Fetching the pinned commit failed: the engine repository cannot be reached (offline, or a network or proxy problem)", /network connection or proxy/],
    ["Checking out the pinned commit failed: untracked files in the engine folder are in the way (git lists them above); move them out of the engine folder", /Move the files git lists/],
    ["Fetching the pinned commit failed: the pinned commit or the engine repository cannot be found", /"repository" and "commit" in icode\/engine.json/],
    ["Installing the engine's dependencies failed: corepack pnpm install --frozen-lockfile exited 1", /reach the npm registry/],
    ["Something else broke", /Fix the cause above/],
  ])("%s → a next step", (message, next) => {
    const { code, text } = setup(failing(message));
    expect(code).toBe(1);
    expect(text.split("\n")).toHaveLength(2);
    expect(text.split("\n")[0]).toBe(`Setup failed. ${message}.`);
    expect(text.split("\n")[1]).toMatch(next);
    expect(text).toMatch(/npm run setup` again\.$/);
  });

  test("a real failed clone ends in a plain message, and the course folder is untouched", () => {
    rmSync(engine, { recursive: true, force: true });
    mkdirSync(join(dir, "course", ".workshop"), { recursive: true });
    writeFileSync(join(dir, "course", ".workshop", "progress.json"), "{}\n");
    pin = { repository: join(dir, "no-such-repository"), commit: second };
    const { code, text } = setup((e, p, r, log) => checkoutPin(e, p, r, quiet, log));
    expect(code).toBe(1);
    expect(text).toMatch(new RegExp(`^${FIRST_CLONE.replace(/[()]/g, "\\$&")}\nSetup failed\. Cloning the engine failed: the pinned commit or the engine repository cannot be found\.\nNext: Check "repository"`));
    expect(readFileSync(join(dir, "course", ".workshop", "progress.json"), "utf8")).toBe("{}\n");
  });

  test("an ICODE_ENGINE_DIR checkout only installs, and a failed install is a plain message", () => {
    let synced = 0;
    const ok = setupEngine({ engine, pin, root: dir, external: true, log: () => {}, sync: () => synced++, install: () => {} });
    expect(ok).toBe(0);
    expect(synced).toBe(0);
    const { code, text } = setup(() => synced++, { external: true, install: failing("Installing the engine's dependencies failed: npx exited 1") });
    expect(code).toBe(1);
    expect(synced).toBe(0);
    expect(text).toMatch(/^Setup failed\. Installing the engine's dependencies failed: npx exited 1\.\nNext: .*npm registry/);
  });

  test("setupFailure never shows a stack, even for a thrown non-Error", () => {
    expect(setupFailure("plain text")).toBe("Setup failed. plain text.\nNext: Fix the cause above, then run `npm run setup` again.");
    expect(setupFailure(undefined)).toMatch(/^Setup failed\. unknown error\./);
    expect(setupFailure(new Error("ends with a period."))).toMatch(/^Setup failed\. ends with a period\.\n/);
  });
});

describe("the launcher", () => {
  // run.mjs, engine-lib.mjs and python-env.mjs copied into a throwaway course whose engine.json points at a repository that doesn't exist.
  const here = dirname(fileURLToPath(import.meta.url));
  const launcher = () => {
    const course = join(dir, "launcher-course");
    mkdirSync(join(course, "icode"), { recursive: true });
    for (const name of ["run.mjs", "engine-lib.mjs", "python-env.mjs"]) writeFileSync(join(course, "icode", name), readFileSync(join(here, name)));
    writeFileSync(join(course, "icode", "engine.json"), JSON.stringify({ repository: join(dir, "missing-engine"), commit: second }));
    return course;
  };
  const env = { ...process.env, ICODE_ENGINE_DIR: "", ICODE_SKIP_ENGINE_CHECK: "" };
  delete env.ICODE_ENGINE_DIR;
  delete env.ICODE_SKIP_ENGINE_CHECK;

  test("npm run setup that fails prints the first-run line and a plain message, exits 1, and shows no stack trace", () => {
    const course = launcher();
    const result = spawnSync(process.execPath, [join(course, "icode", "run.mjs"), "setup"], { cwd: course, encoding: "utf8", env });
    expect(result.status).toBe(1);
    expect(result.stderr).toContain(FIRST_CLONE);
    expect(result.stderr).toMatch(/Setup failed\. Cloning the engine failed: .*\.\nNext: .*npm run setup` again\./);
    expect(result.stderr).not.toMatch(/\n\s+at |node:internal|Error:/);
  });

  test("a command with no engine and ICODE_SKIP_ENGINE_CHECK=1 says to run setup, with no stack trace", () => {
    const course = launcher();
    const result = spawnSync(process.execPath, [join(course, "icode", "run.mjs"), "validate"], { cwd: course, encoding: "utf8", env: { ...env, ICODE_SKIP_ENGINE_CHECK: "1" } });
    expect(result.status).toBe(1);
    expect(result.stderr).toMatch(/is missing, not on [0-9a-f]{7} \(pinned in icode\/engine.json\)\./);
    expect(result.stderr).toMatch(/There is no Icode engine in .*Run `npm run setup` first/);
    expect(result.stderr).not.toMatch(/\n\s+at |node:internal/);
  });
});
