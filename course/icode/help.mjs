#!/usr/bin/env node
// `npm run help`: a set-up tutorial in the terminal. It looks at this computer, says which steps are done, explains the
// others and gives the next command. It only looks: it installs, starts, changes and deletes nothing.
import { spawnSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const VIDEO = "https://cdn.jsdelivr.net/gh/IcodeNet/Icode-workshop@bd0797be1fec09676fd2e42664b6fc4026d1062d/docs/video/workshop-how-it-works-90s.mp4";
const OLLAMA_URL = "http://127.0.0.1:11434";

/** True when version text such as "Python 3.12.4" is `minimum` or later, compared as numbers. */
export function atLeast(text, minimum) {
  const numbers = (value) => (/\d+(\.\d+)*/.exec(value ?? "")?.[0] ?? "").split(".").map(Number);
  const [have, need] = [numbers(text), numbers(minimum)];
  if (!text) return false;
  for (let i = 0; i < need.length; i++) if ((have[i] ?? 0) !== need[i]) return (have[i] ?? 0) > need[i];
  return true;
}

/**
 * The first line that a command prints for its version, or null when none is installed. With `minimum`, the first
 * command that is new enough wins, as in the set-up; when all are older, the first one found is returned.
 */
export function versionOf(commands, run = spawnSync, minimum) {
  let older = null;
  for (const command of commands) {
    const result = run(command, ["--version"], { encoding: "utf8", windowsHide: true });
    if (result.error || result.status !== 0) continue;
    const version = (result.stdout || result.stderr).trim().split("\n")[0];
    if (!minimum || atLeast(version, minimum)) return version;
    older ??= version;
  }
  return older;
}

async function ollamaModels(fetchImpl) {
  try {
    const response = await fetchImpl(`${OLLAMA_URL}/api/tags`, { signal: AbortSignal.timeout(2000) });
    return ((await response.json()).models ?? []).map((model) => String(model.name));
  } catch {
    return null;
  }
}

/** The set-up steps in order: {title, state: "done" | "to do" | "optional", why, found?, command?, link?}. */
export async function steps({ root, run = spawnSync, fetchImpl = fetch, node = process.version, exists = existsSync }) {
  const course = JSON.parse(readFileSync(join(root, "course.json"), "utf8"));
  const pkg = JSON.parse(readFileSync(join(root, "package.json"), "utf8"));
  const needed = pkg.engines.node.replace(/^\D+/, "");
  const list = [
    { title: `Node.js ${needed} or later`, state: atLeast(node, needed) ? "done" : "to do", found: node, why: "It runs the workshop, the page where you read lessons and write code.", link: "https://nodejs.org/en/download" },
  ];
  const git = versionOf(["git"], run);
  list.push({ title: "Git", state: git ? "done" : "to do", found: git, why: "It downloads the course and its updates.", link: "https://git-scm.com/downloads" });
  for (const { requires } of course.tracks ?? []) {
    if (requires?.tool !== "Python") continue;
    const python = versionOf([process.env.PYTHON, "python3", "python"].filter(Boolean), run, requires.minVersion);
    list.push({ title: `Python ${requires.minVersion} or later`, state: atLeast(python, requires.minVersion) ? "done" : "to do", found: python, why: "You write your code in it.", link: requires.installUrl });
  }
  // pytest is one of the packages that set-up installs last, so an interrupted set-up does not count as done.
  const pytest = [join(root, ".venv", "bin", "pytest"), join(root, ".venv", "Scripts", "pytest.exe")];
  const installed = exists(join(root, ".icode/engine/package.json")) && (!pkg.scripts["setup:python"] || pytest.some((path) => exists(path)));
  list.push({ title: "The course's own files", state: installed ? "done" : "to do", why: "One command downloads the workshop and the packages into this course's folder. It takes a few minutes, once.", command: "npm run setup" });
  const model = pkg.config?.localModel;
  if (pkg.scripts["local-model"] && model) {
    const models = await ollamaModels(fetchImpl);
    const ready = Boolean(models?.includes(model.includes(":") ? model : `${model}:latest`));
    list.push({
      title: `Ollama and the model ${model}`,
      state: ready ? "done" : "optional",
      why: "Ollama is a free program that runs models on your own computer. The tests work without it. You need it to try your code with a real model. The command starts Ollama and downloads the model if it is missing, or shows how to install Ollama. It deletes nothing.",
      command: "npm run local-model",
      link: "https://ollama.com/download (skip this if you already have it)",
    });
  }
  return { title: course.title, list };
}

/** The tutorial as text. */
export function render({ title, list }) {
  const mark = { done: "[done]    ", "to do": "[to do]   ", optional: "[optional]" };
  const lines = [title, "", "Set-up, step by step. This command only looks at your computer. It changes nothing.", ""];
  list.forEach((step, i) => {
    lines.push(`${i + 1}. ${mark[step.state]} ${step.title}${step.state === "done" && step.found ? ` (found ${step.found})` : ""}`);
    if (step.state === "done") return;
    if (step.found) lines.push(`     Found: ${step.found}`);
    lines.push(`     ${step.why}`);
    if (step.link) lines.push(`     Get it:  ${step.link}`);
    if (step.command) lines.push(`     Run:     ${step.command}`);
  });
  const next = list.find((step) => step.state === "to do");
  lines.push("");
  if (next) lines.push(`Next: ${next.title}. ${next.command ? `Run \`${next.command}\`` : `Install it from ${next.link}`}, then run \`npm run help\` again.`);
  else
    lines.push(
      "Next: run `npm start`. It prints an address: open it in your browser. Press Ctrl+C in this terminal to stop.",
      "",
      "How a lesson works",
      "  1. Read the lesson on the left, and answer the check questions.",
      "  2. Write your code in \"Your code\", then choose \"Run tests\". Red at the start is normal.",
      "  3. Stuck? \"Compare\" shows your code beside the solution.",
      `  Watch it in 1 minute 24 seconds: ${VIDEO}`,
      "",
      ...(list.some((step) => step.state === "optional") ? ["To try a real model later, run `npm run local-model`.", ""] : []),
      "Something wrong? Run `npm run doctor`: it checks the set-up and names what to fix.",
    );
  return lines.join("\n");
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href)
  console.log(render(await steps({ root: resolve(dirname(fileURLToPath(import.meta.url)), "..") })));
