#!/usr/bin/env node
// "Learn alongside" boxes: each step's lab.json may list Microsoft Learn material in "learn", and the lesson README shows
// it as a callout before the check questions. lab.json is the source; `npm run learn:write` renders the callout, and
// icode/learn.test.mjs checks that every list is valid and every README matches it.
import { readFileSync, writeFileSync, readdirSync, existsSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

export const TYPES = ["learning path", "module", "exercise", "quickstart", "tutorial", "how-to", "guide", "sample", "doc", "credential"];
export const RELATIONS = { ahead: "before this step", alongside: "alongside this step", deeper: "to go deeper" };
export const START = "<!-- learn:start (generated from lab.json by npm run learn:write) -->";
export const END = "<!-- learn:end -->";
/** Microsoft Learn, and Microsoft's own sample repositories on GitHub. */
const HOSTS = [/^https:\/\/learn\.microsoft\.com\//, /^https:\/\/github\.com\/(Azure|Azure-Samples|microsoft|MicrosoftLearning)\//];
const MAX_ITEMS = 3;
/**
 * Retired Microsoft Learn training and credentials. Their URLs redirect to unrelated pages with status 200, so a link
 * checker passes them; this list catches them instead. The list holds Learn pages known to be retired, whatever the
 * course; keep it, and add any retired page a course finds. The tests in learn.test.mjs use two of its entries.
 */
export const RETIRED = [
  "training/paths/implement-knowledge-mining-azure-cognitive-search",
  "training/modules/intro-to-azure-search",
  "training/modules/search-data-outside-azure-platform-cognitive-search",
  "training/modules/create-azure-ai-custom-skill",
  "training/modules/create-knowledge-store-azure-cognitive-search",
  "training/modules/create-azure-cognitive-search-solution",
  "training/modules/maintain-azure-cognitive-search-solution",
  "training/modules/use-semantic-search",
  "training/modules/improve-search-results-vector-search",
  "training/modules/build-copilot-ai-studio",
  "training/modules/use-own-data-azure-openai",
  "training/modules/develop-ai-agent-azure/",
  "training/modules/develop-multi-agent-azure-ai-foundry",
  "credentials/applied-skills/implement-knowledge-mining-with-azure-ai-search",
];
/** The retired Learn URLs a text links to. */
export const retiredLinks = (text) => (text.match(/https:\/\/learn\.microsoft\.com\/[^\s)"'>\]]*/g) ?? []).filter((url) => RETIRED.some((r) => `${url}/`.includes(r)));

/** Every problem with one step's "learn" list. */
export function learnProblems(learn) {
  if (learn === undefined) return [];
  if (!Array.isArray(learn)) return ['"learn" must be a list'];
  const problems = [];
  if (learn.length === 0) problems.push('"learn" is empty: remove it instead');
  if (learn.length > MAX_ITEMS) problems.push(`"learn" has ${learn.length} items; a box holds at most ${MAX_ITEMS}`);
  const seen = new Set();
  learn.forEach((item, i) => {
    const at = `learn[${i}]`;
    if (typeof item?.title !== "string" || !item.title.trim() || /[\[\]]/.test(item.title)) problems.push(`${at}: a title without brackets is required`);
    if (typeof item?.url !== "string" || !HOSTS.some((h) => h.test(item.url))) problems.push(`${at}: url must be on learn.microsoft.com or a Microsoft GitHub organisation`);
    else if (retiredLinks(item.url).length) problems.push(`${at}: ${item.url} is retired training`);
    else if (seen.has(item.url)) problems.push(`${at}: ${item.url} is listed twice`);
    else seen.add(item.url);
    if (!TYPES.includes(item?.type)) problems.push(`${at}: type must be one of ${TYPES.join(", ")}`);
    if (!Number.isInteger(item?.minutes) || item.minutes < 1) problems.push(`${at}: minutes must be a positive integer`);
    if (!(item?.relation in RELATIONS)) problems.push(`${at}: relation must be ahead, alongside or deeper`);
    if (typeof item?.why !== "string" || !/\.$/.test(item.why.trim())) problems.push(`${at}: why must be one sentence ending in a full stop`);
  });
  return problems;
}

const duration = (m) => (m >= 120 ? `about ${Math.round(m / 60)} hours` : `about ${m} min`);

/** The callout for one step's list. */
export function renderLearnBox(learn) {
  const lines = [START, "> [!TIP]", "> **Learn alongside.** Microsoft Learn material for this step:", ">"];
  for (const item of learn) lines.push(`> - [${item.title}](${item.url}) · ${item.type} · ${duration(item.minutes)} · ${RELATIONS[item.relation]}. ${item.why.trim()}`);
  lines.push(END);
  return lines.join("\n");
}

/** The README with its box replaced, inserted before the check questions, or removed when the list is absent. */
export function withLearnBox(readme, learn) {
  const block = new RegExp(`${escape(START)}[\\s\\S]*?${escape(END)}\\n\\n`);
  const stripped = readme.replace(block, "");
  if (!learn) return stripped;
  const anchor = stripped.search(/^## (Check questions|Interview question)$/m);
  if (anchor < 0) throw new Error("the lesson has no check questions to put the box before");
  return `${stripped.slice(0, anchor)}${renderLearnBox(learn)}\n\n${stripped.slice(anchor)}`;
}
function escape(s) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export function stepDirs(course) {
  return readdirSync(join(course, "exercises"), { withFileTypes: true })
    .filter((d) => d.isDirectory() && /^\d+$/.test(d.name) && existsSync(join(course, "exercises", d.name, "lab.json")))
    .map((d) => join(course, "exercises", d.name));
}

if (process.argv[1] === fileURLToPath(import.meta.url) && process.argv[2] === "write") {
  const course = resolve(dirname(fileURLToPath(import.meta.url)), "..");
  for (const dir of stepDirs(course)) {
    const lab = JSON.parse(readFileSync(join(dir, "lab.json"), "utf8"));
    const problems = learnProblems(lab.learn);
    if (problems.length) throw new Error(`${dir}: ${problems.join("; ")}`);
    const path = join(dir, "README.md");
    const readme = readFileSync(path, "utf8");
    const next = withLearnBox(readme, lab.learn);
    if (next !== readme) writeFileSync(path, next), console.log(`updated ${path}`);
  }
}
