// A temporary copy of the course for the acceptance and browser tests, so every engine write lands in the copy's own
// .workshop and the learner's playgrounds, backups and progress stay byte for byte as they are.
import { createHash } from "node:crypto";
import { existsSync, rmSync } from "node:fs";
import { cp, mkdtemp, readFile, readdir, symlink } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, relative } from "node:path";

const hash = (data) => createHash("sha256").update(data).digest("hex");

/** A sha256 of every file under dir, keyed by its path relative to dir ("dir" for folders). A missing dir is empty. */
export async function stateHashes(dir) {
  const entries = await readdir(dir, { recursive: true, withFileTypes: true }).catch((error) => {
    if (error.code === "ENOENT") return [];
    throw error;
  });
  const result = {};
  for (const e of entries) {
    const name = relative(dir, join(e.parentPath, e.name)).split("\\").join("/");
    result[name] = e.isFile() ? hash(await readFile(join(e.parentPath, e.name))) : e.isDirectory() ? "dir" : "other";
  }
  return result;
}

/** An empty temporary folder named icode-<name>-*, removed when this process exits. */
export async function scratchDir(name) {
  const scratch = await mkdtemp(join(tmpdir(), `icode-${name}-`));
  process.on("exit", () => rmSync(scratch, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }));
  return scratch;
}

/** Copies the course into scratch without the learner's .workshop, and links node_modules as a junction. */
export async function copyCourse(root, scratch) {
  for (const name of ["course.json", "package.json", "icode", "exercises"])
    await cp(join(root, name), join(scratch, name), { recursive: true, filter: (src) => !/[\\/]node_modules([\\/]|$)/.test(relative(root, src)) });
  // The copy shares the course's node_modules and Python environment.
  for (const name of ["node_modules", ".venv"]) if (existsSync(join(root, name))) await symlink(join(root, name), join(scratch, name), "junction");
}
