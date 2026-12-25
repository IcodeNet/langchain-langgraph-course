#!/usr/bin/env node
// Runs the pinned Icode Workshop engine against this course.
import { spawn } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { dirname, resolve, join } from "node:path";
import { fileURLToPath } from "node:url";
import { ensureEnginePinned, readPin, setupEngine, syncEngine } from "./engine-lib.mjs";
import { useCourseVenv } from "./python-env.mjs";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const engine = resolve(root, process.env.ICODE_ENGINE_DIR || ".icode/engine");
const command = process.argv[2] || "start";
let pin;
try {
  pin = readPin(join(root, "icode/engine.json"));
} catch (error) {
  console.error(error.message);
  process.exit(1);
}

// setup moves the engine to the pin and installs it. Every other command first checks the engine is on the pin and,
// when it is not, runs the same steps (ICODE_SKIP_ENGINE_CHECK=1 only warns). ICODE_ENGINE_DIR checkouts run as they are.
// A failed setup prints the failing step and the next thing to try, and exits 1; never a stack trace.
if (command === "setup" && !process.env.ICODE_ENGINE_DIR) {
  const code = setupEngine({ engine, pin, root });
  if (code !== 0) process.exit(code);
} else if (command !== "setup") {
  try {
    ensureEnginePinned({ engine, pin, update: () => syncEngine(engine, pin, root) });
  } catch (error) {
    console.error(error.message);
    process.exit(1);
  }
}
if (!existsSync(join(engine, "package.json"))) {
  console.error(`There is no Icode engine in ${engine}. Run \`npm run setup\` first, or set ICODE_ENGINE_DIR to an Icode Workshop checkout.`);
  process.exit(1);
}
// With ICODE_ENGINE_DIR, setup installs that checkout's dependencies when it has none.
if (command === "setup" && process.env.ICODE_ENGINE_DIR) {
  const code = setupEngine({ engine, pin, root, external: true });
  if (code !== 0) process.exit(code);
}

// The track a command runs in. ICODE_TRACK wins; otherwise the learner's choice (.workshop/track.json); otherwise the
// course default, the first track in course.json, with one line saying how to switch. The default is not saved, so
// the app still offers its track chooser. start, validate and the track commands decide for themselves.
function trackArgs(args) {
  const tracks = JSON.parse(readFileSync(join(root, "course.json"), "utf8")).tracks ?? [];
  if (!tracks.length || ["start", "validate", "track", "tracks"].includes(command)) return [];
  if (args.includes("--track") || args.includes("--all-tracks")) return [];
  if (process.env.ICODE_TRACK) return ["--track", process.env.ICODE_TRACK];
  try {
    const chosen = JSON.parse(readFileSync(join(root, ".workshop", "track.json"), "utf8")).selected;
    if (tracks.some((track) => track.id === chosen)) return [];
  } catch {
    // Nothing chosen yet.
  }
  const fallback = tracks[0].id;
  const others = tracks.filter((track) => track.id !== fallback).map((track) => track.id);
  if (others.length) console.error(`Track: ${fallback} (the course default). To switch, run \`npm run track ${others[0]}\` or use the track chooser in the app.`);
  return ["--track", fallback];
}

const passed = process.argv.slice(2);
// The Python adapter runs `python3 -m pytest`: the course's virtual environment (course/.venv) comes first on PATH.
const child = spawn(process.execPath, [join(engine, "packages/cli/bin.mjs"), ...passed, ...trackArgs(passed), "--content", root], {
  stdio: "inherit",
  env: useCourseVenv(root, { ...process.env }),
});
for (const signal of ["SIGINT", "SIGTERM"]) process.on(signal, () => child.kill(signal));
child.on("exit", (code) => {
  process.exitCode = code ?? 1;
  if (command === "setup" && code === 0) console.log("New here? `npm run help` shows the set-up step by step, and what to do next.");
});
