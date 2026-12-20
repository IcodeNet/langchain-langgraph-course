// The "Learn alongside" boxes, run offline in `npm run test:tools`: every lab.json "learn" list is valid, and every
// lesson's box matches its list (run `npm run learn:write` after changing one).
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, test } from "vitest";
import { END, START, learnProblems, renderLearnBox, retiredLinks, stepDirs, withLearnBox } from "./learn.mjs";

const course = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const item = { title: "Quickstart: Vector search", url: "https://learn.microsoft.com/en-us/azure/search/search-get-started-vector", type: "quickstart", minutes: 30, relation: "alongside", why: "Runs a first query with the SDK." };
const lesson = "# Step\n\n## Theory\n\nText.\n\n## Check questions\n\n```question\nprompt: p\nanswer: a\n```\n";

describe("learn lists", () => {
  test("a valid list has no problems; a missing list is fine", () => {
    expect(learnProblems([item])).toEqual([]);
    expect(learnProblems(undefined)).toEqual([]);
  });

  test("hosts, types, relations, minutes, sentences and size are checked", () => {
    expect(learnProblems([{ ...item, url: "https://example.com/x" }]).join()).toMatch(/learn\.microsoft\.com/);
    expect(learnProblems([{ ...item, type: "video" }]).join()).toMatch(/type must be/);
    expect(learnProblems([{ ...item, relation: "later" }]).join()).toMatch(/relation/);
    expect(learnProblems([{ ...item, minutes: 0 }]).join()).toMatch(/minutes/);
    expect(learnProblems([{ ...item, why: "no stop" }]).join()).toMatch(/full stop/);
    expect(learnProblems([item, item]).join()).toMatch(/listed twice/);
    expect(learnProblems([1, 2, 3, 4].map((n) => ({ ...item, url: `${item.url}?${n}` }))).join()).toMatch(/at most 3/);
    expect(learnProblems([]).join()).toMatch(/empty/);
  });

  test("the box goes before the check questions, is replaced in place, and is removed with the list", () => {
    const once = withLearnBox(lesson, [item]);
    expect(once).toContain(`${START}\n> [!TIP]`);
    expect(once.indexOf(END)).toBeLessThan(once.indexOf("## Check questions"));
    expect(once).toContain("> - [Quickstart: Vector search](https://learn.microsoft.com/en-us/azure/search/search-get-started-vector) · quickstart · about 30 min · alongside this step. Runs a first query with the SDK.");
    expect(withLearnBox(once, [item])).toBe(once);
    expect(withLearnBox(once, undefined)).toBe(lesson);
    expect(renderLearnBox([{ ...item, minutes: 360 }])).toContain("about 6 hours");
    expect(() => withLearnBox("# No questions\n", [item])).toThrow(/no check questions/);
  });
});

describe("retired training", () => {
  test("a retired module is caught with or without its trailing slash; a live one is not", () => {
    expect(retiredLinks("[a](https://learn.microsoft.com/en-us/training/modules/use-semantic-search/) and https://learn.microsoft.com/en-us/training/modules/use-semantic-search")).toHaveLength(2);
    expect(retiredLinks("https://learn.microsoft.com/en-us/training/modules/develop-ai-agents-azure-vs-code/")).toEqual([]);
    expect(learnProblems([{ title: "x", url: "https://learn.microsoft.com/en-us/training/modules/intro-to-azure-search/", type: "module", minutes: 5, relation: "ahead", why: "x." }]).join()).toMatch(/retired/);
  });

  test("no lesson, recap or course page links to retired training", () => {
    const pages = [join(course, "README.md"), join(course, "exercises", "README.md"), ...stepDirs(course).map((d) => join(d, "README.md"))].filter((p) => existsSync(p));
    const found = pages.flatMap((p) => retiredLinks(readFileSync(p, "utf8")).map((url) => `${p.slice(course.length + 1)}: ${url}`));
    expect(found).toEqual([]);
  });
});

describe("the course's boxes", () => {
  for (const dir of stepDirs(course)) {
    const lab = JSON.parse(readFileSync(join(dir, "lab.json"), "utf8"));
    const readme = readFileSync(join(dir, "README.md"), "utf8");
    const step = dir.split(/[\\/]/).at(-1);
    test(`step ${step}: the learn list is valid and the lesson's box matches it`, () => {
      expect(learnProblems(lab.learn)).toEqual([]);
      if (lab.isRecap) expect(lab.learn, "recaps use Further reading, not a box").toBeUndefined();
      expect(readme).toBe(withLearnBox(readme, lab.learn));
      if (!lab.learn) expect(readme).not.toContain(START);
    });
  }
});
