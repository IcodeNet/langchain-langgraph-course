import { describe, expect, it } from "vitest";
import { atLeast, parseVersion, useCourseVenv, venvBin } from "./python-env.mjs";

describe("python-env", () => {
  it("reads a version from Python's output", () => {
    expect(parseVersion("Python 3.12.4")).toEqual([3, 12, 4]);
    expect(parseVersion("Python 3.11")).toEqual([3, 11, 0]);
    expect(parseVersion("no version here")).toBeNull();
  });

  it("compares versions as numbers, not as text", () => {
    expect(atLeast([3, 11, 0])).toBe(true);
    expect(atLeast([3, 13, 1])).toBe(true);
    expect(atLeast([3, 9, 18])).toBe(false);
    expect(atLeast([2, 7, 18])).toBe(false);
    expect(atLeast([4, 0, 0])).toBe(true);
  });

  it("leaves PATH alone when there is no virtual environment", () => {
    const env = { PATH: "/usr/bin" };
    expect(useCourseVenv("/nonexistent-course-root", env).PATH).toBe("/usr/bin");
  });

  it("names the environment's executables folder", () => {
    expect(venvBin("/course")).toMatch(/\.venv[\\/](bin|Scripts)$/);
  });
});
