#!/usr/bin/env node
// `npm run local-model`: gets the course's free local model ready through Ollama.
//
// It checks that Ollama's server answers, starts it when it is installed and not running, and downloads the course's
// model when it is missing. When Ollama is not installed it prints the download link and the install command, and
// stops: running an installer is the learner's decision. The lessons' tests never need any of this.
//
// Exit codes: 0 ready, 1 failed, 2 Ollama is not installed.
import { spawn, spawnSync } from "node:child_process";
import { openSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { DEFAULT_MODEL, OLLAMA_URL } from "./python-env.mjs";

export const DOWNLOAD = "https://ollama.com/download";
export const EXIT = Object.freeze({ ready: 0, failed: 1, notInstalled: 2 });

/** The model to prepare: COURSE_CHAT_MODEL, as in the lessons, or the course's default. Null when it is not a model name. */
export function chosenModel(env = process.env) {
  const model = env.COURSE_CHAT_MODEL || DEFAULT_MODEL;
  return /^[A-Za-z0-9][A-Za-z0-9._\-/]*(:[A-Za-z0-9._\-]+)?$/.test(model) ? model : null;
}

/** What to do when Ollama is missing. Printed only: nothing is installed without the learner. */
export function installHelp(platform = process.platform) {
  const command = {
    darwin: ["", "or with Homebrew:", "", "  brew install ollama"],
    linux: ["", "or with Ollama's own installer, a script that asks for your password (you can read it at that address first):", "", "  curl -fsSL https://ollama.com/install.sh | sh"],
    win32: [],
  }[platform] ?? [];
  return [
    "Ollama is not installed. It is a free program that runs models on your own computer, with no account.",
    `Download it from ${DOWNLOAD} and open it once,`.replace(/,$/, command.length ? "," : "."),
    ...command,
    "",
    "Then run `npm run local-model` again. In a terminal that was already open, the new command may not be found: open a new one.",
  ].join("\n");
}

/** The names of the downloaded models, or null when the server does not answer. */
export async function listModels(fetchImpl = fetch, timeoutMs = 3000) {
  try {
    const response = await fetchImpl(`${OLLAMA_URL}/api/tags`, { signal: AbortSignal.timeout(timeoutMs) });
    if (!response.ok) return null;
    return ((await response.json()).models ?? []).map((model) => String(model.name));
  } catch {
    return null;
  }
}

/** Is `model` among `names`? A name without a tag means ":latest". */
export function hasModel(names, model) {
  return names.includes(model.includes(":") ? model : `${model}:latest`);
}

function startServer(launch) {
  const log = join(tmpdir(), "ollama-serve.log");
  const out = openSync(log, "a");
  // This computer only, whatever OLLAMA_HOST says.
  const child = launch("ollama", ["serve"], { detached: true, stdio: ["ignore", out, out], env: { ...process.env, OLLAMA_HOST: new URL(OLLAMA_URL).host } });
  child.on?.("error", () => {});
  child.unref?.();
  return { log, child };
}

function pull(model, launch) {
  return new Promise((done) => {
    const child = launch("ollama", ["pull", model], { stdio: "inherit", env: { ...process.env, OLLAMA_HOST: new URL(OLLAMA_URL).host } });
    child.on("error", () => done(1));
    child.on("close", (code) => done(code ?? 1));
  });
}

/** The whole check. Every side effect is a parameter, so the tests run it offline. Returns one of EXIT. */
export async function main({
  env = process.env,
  platform = process.platform,
  log = console.log,
  error = console.error,
  run = spawnSync,
  launch = spawn,
  fetchImpl = fetch,
  wait = (ms) => new Promise((done) => setTimeout(done, ms)),
  attempts = 40,
} = {}) {
  const model = chosenModel(env);
  if (!model) {
    error(`COURSE_CHAT_MODEL is not a model name: ${env.COURSE_CHAT_MODEL}`);
    return EXIT.failed;
  }
  let models = await listModels(fetchImpl);
  if (models === null) {
    const version = run("ollama", ["--version"], { encoding: "utf8" });
    if (version.error || version.status !== 0) {
      error(installHelp(platform));
      return EXIT.notInstalled;
    }
    log("Ollama is installed and not running. Starting it in the background ...");
    const server = startServer(launch);
    for (let i = 0; i < attempts && models === null; i++) {
      await wait(500);
      models = await listModels(fetchImpl);
    }
    if (models === null) {
      server.child.kill?.();
      error(`Ollama did not start. Open the Ollama app, or run \`ollama serve\` in another terminal, then run this again. Its messages are in ${server.log}.`);
      return EXIT.failed;
    }
  }
  log("ok    Ollama is running");
  if (!hasModel(models, model)) {
    log(`Downloading ${model}${model === DEFAULT_MODEL ? " (about 2 GB, once)" : ""} ...`);
    if ((await pull(model, launch)) !== 0) {
      error(`The download of ${model} failed. Check your network connection, your free disk space and the name at https://ollama.com/library, then run this again.`);
      return EXIT.failed;
    }
  }
  log(`ok    ${model} is ready. It is free and runs on this computer.`);
  return EXIT.ready;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) process.exitCode = await main();
