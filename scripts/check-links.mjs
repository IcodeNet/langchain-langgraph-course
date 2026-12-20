#!/usr/bin/env node
// Link health for the course: every external link in lessons, course pages and docs.
//
// - learn.microsoft.com: the page must exist, checked through Microsoft's public Learn MCP server
//   (https://learn.microsoft.com/api/mcp, tool microsoft_docs_fetch). A redirect to another page is reported with
//   its canonical URL, and #anchors must match a heading of the fetched page.
// - aka.ms and other hosts: HEAD (GET when HEAD is refused), following redirects.
// - Hosts in scripts/link-allowlist.json (sign-in-only or known-flaky) are skipped.
// - Every network call is retried with exponential backoff, so a transient error doesn't fail a build.
//
// Usage:
//   node scripts/check-links.mjs                       every link in the course
//   node scripts/check-links.mjs --files a.md,b.md     only these files (the PR job passes the changed files)
//   node scripts/check-links.mjs --report out.json     also write a JSON report
//   node scripts/check-links.mjs --fix                 rewrite moved Learn links in place and propose replacements
//                                                      for dead ones (microsoft_docs_search); writes the proposals
//                                                      into the report. Never commits.
// Exit code: 1 when a link is dead, its anchor is missing or it can't be checked; redirects alone don't fail.
import { readFileSync, readdirSync, statSync, writeFileSync, existsSync } from "node:fs";
import { join, relative, resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

export const MCP_ENDPOINT = "https://learn.microsoft.com/api/mcp";
export const LEARN_HOST = "learn.microsoft.com";
/** What microsoft_docs_fetch answers for a page it can't retrieve. */
export const NOT_FOUND = /could not be retrieved|404|not found/i;
const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const SKIP_DIRS = new Set(["node_modules", ".icode", ".workshop", ".git", "acceptance-results", "playwright-report"]);

// ---------------------------------------------------------------- collect

/** Markdown files that hold lessons and course pages. */
export function courseFiles(root = ROOT) {
  const out = [];
  const walk = (dir) => {
    for (const name of readdirSync(dir)) {
      if (SKIP_DIRS.has(name)) continue;
      const path = join(dir, name);
      if (statSync(path).isDirectory()) walk(path);
      else if (name.endsWith(".md")) out.push(path);
    }
  };
  walk(join(root, "course"));
  if (existsSync(join(root, "docs"))) walk(join(root, "docs"));
  for (const top of ["README.md"]) if (existsSync(join(root, top))) out.push(join(root, top));
  return out.sort();
}

/** External links in one markdown text: `[text](url)` and `<url>`, with the nearest heading above each. */
export function extractLinks(markdown, file = "") {
  const links = [];
  let heading = "";
  let fenced = false;
  markdown.split("\n").forEach((line, index) => {
    if (/^\s*```/.test(line)) fenced = !fenced;
    if (fenced) return;
    const h = /^#{1,6}\s+(.*)$/.exec(line);
    if (h) heading = h[1].trim();
    for (const m of line.matchAll(/\[([^\]]*)\]\((https?:\/\/[^)\s]+)\)|<(https?:\/\/[^>\s]+)>/g)) {
      const url = (m[2] ?? m[3]).replace(/[.,;:]+$/, "");
      links.push({ url, text: m[1] ?? "", file, line: index + 1, heading });
    }
  });
  return links;
}

// ---------------------------------------------------------------- helpers

export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** The longest Retry-After the checker waits for, in milliseconds. */
export const MAX_RETRY_AFTER_MS = 60_000;

/** Milliseconds a Retry-After header asks for (seconds or an HTTP date), or null. */
export function retryAfterMs(value, now = Date.now()) {
  if (value == null || value === "") return null;
  const ms = /^\d+$/.test(String(value).trim()) ? Number(value) * 1000 : Date.parse(value) - now;
  return Number.isFinite(ms) ? Math.min(Math.max(ms, 0), MAX_RETRY_AFTER_MS) : null;
}

/** An error for a 429 or 5xx response, carrying the server's Retry-After for `withRetry`. */
export function httpError(r) {
  return Object.assign(new Error("HTTP " + r.status), { status: r.status, retryAfterMs: retryAfterMs(r.headers?.get?.("retry-after")) });
}

/**
 * Spaces out requests to one host: one at a time, at least `spacingMs` apart. `slow()` doubles the spacing (up to
 * `maxMs`) after the host answers 429, so a whole sweep backs off instead of every request failing.
 */
export function createGate({ spacingMs = 250, maxMs = 4000, wait = sleep, now = Date.now } = {}) {
  let tail = Promise.resolve();
  let last = -Infinity;
  const gate = {
    spacingMs,
    run(fn) {
      const next = tail.then(async () => {
        const delay = last + gate.spacingMs - now();
        if (delay > 0) await wait(delay);
        last = now();
        return fn();
      });
      tail = next.catch(() => {});
      return next;
    },
    slow() {
      gate.spacingMs = Math.min(maxMs, Math.max(gate.spacingMs * 2, 250));
    },
  };
  return gate;
}

/** No spacing: every request runs at once (tests, and hosts without a gate). */
export const OPEN_GATE = Object.freeze({ run: (fn) => fn(), slow() {} });

/** Retries of a Learn HEAD: Learn answers bursts of HEADs with 429, so these wait longer than other retries. */
export const headRetry = (fn) => withRetry(fn, { attempts: 5, baseMs: 2000 });

/** A 429 or 5xx response throws (so `withRetry` retries it); any other response is returned. */
export function throwIfTransient(r) {
  if (r.status === 429 || r.status >= 500) throw httpError(r);
  return r;
}

/**
 * Retry `fn` on thrown errors: `attempts` tries with exponential backoff from `baseMs`, or the error's
 * `retryAfterMs` (from a Retry-After header) when that is longer.
 */
export async function withRetry(fn, { attempts = 3, baseMs = 500, wait = sleep } = {}) {
  let last;
  for (let i = 0; i < attempts; i++) {
    try {
      return await fn(i);
    } catch (e) {
      last = e;
      if (i < attempts - 1) await wait(Math.max(baseMs * 2 ** i, e?.retryAfterMs ?? 0));
    }
  }
  throw last;
}

/** Same page, ignoring the locale segment, a trailing slash and the query and fragment. */
export function samePage(a, b) {
  const norm = (u) => {
    const x = new URL(u);
    return (x.host + x.pathname.replace(/^\/[a-z]{2}-[a-z]{2}(?=\/)/i, "").replace(/\/$/, "")).toLowerCase();
  };
  return norm(a) === norm(b);
}

// ---------------------------------------------------------------- silent moves

/** The page's title: its first level-1 heading (what microsoft_docs_fetch returns as `# Title`). */
export function pageTitle(markdown) {
  const m = /^#\s+(.+?)\s*#*\s*$/m.exec(markdown);
  return m ? m[1].replace(/[*_`]/g, "").trim() : "";
}

// Words that say nothing about which page a link means.
// Product and domain words that appear on most Learn pages (Azure, search, index, agent, AI) do not tell two pages apart.
const GENERIC = new Set("azure microsoft learn docs documentation the and for with how use using what your into from about overview introduction intro get getting started guide tutorial quickstart concepts concept article page iq foundry ai search index indexes indexing agent agents service services".split(" "));
/** The words of a title that identify a page: lower case, three letters or more, without generic words, crudely stemmed. */
export function titleWords(text) {
  const words = String(text).toLowerCase().replace(/\bfaqs?\b/g, "frequently asked questions").match(/[\p{L}\p{N}]{3,}/gu) ?? [];
  return new Set(words.filter((w) => !GENERIC.has(w)).map((w) => w.replace(/(ing|ies|es|ed|s)$/, "")).filter((w) => w.length >= 3));
}

/**
 * Does the fetched page's title fit the link? With an `expected` title (scripts/link-titles.json) the page title must
 * equal it, ignoring case and punctuation. Otherwise the link text and the title must share at least one identifying
 * word; a link text with fewer than two identifying words (or a bare URL), or a title with none, is not judged.
 */
export function titleFits(title, { text = "", expected } = {}) {
  if (!title) return true;
  const norm = (t) => String(t).toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim();
  if (expected) return norm(title) === norm(expected);
  if (/^https?:\/\//.test(text.trim())) return true;
  const want = titleWords(text);
  if (want.size < 2) return true;
  const have = titleWords(title);
  // A title made only of generic words ("Search indexes in Azure AI Search") says too little to judge.
  if (!have.size) return true;
  return [...want].some((w) => have.has(w));
}

/** The section of a Learn URL: the first path segment after the locale; for training, also the kind and the module or path. */
export function learnSection(href) {
  const parts = new URL(href).pathname.replace(/^\/[a-z]{2}-[a-z]{2}(?=\/)/i, "").split("/").filter(Boolean).map((p) => p.toLowerCase());
  return parts[0] === "training" ? parts.slice(0, 3).join("/") : parts[0] ?? "";
}

/**
 * A page retired in place: Learn keeps the URL and says so near the top ("This credential has been retired",
 * "This module is retired"). Only the opening of the page counts, so a page about retiring something else is not one.
 */
export function retiredNotice(markdown) {
  const body = markdown.replace(/^[\s\S]*?^#\s+.+$/m, "").slice(0, 1200);
  const m = /\b(?:this|the)\b[^.\n]{0,60}?\b(?:has been|have been|is|was|are)\s+retired\b[^.\n]*/i.exec(body);
  return m ? m[0].trim() : null;
}

/** Training pages say what they are: "- Module" or "- Learning Path" under the title. */
const trainingKind = (markdown) => (/^-\s+Learning Path\s*$/m.test(markdown) ? "paths" : /^-\s+Module\s*$/m.test(markdown) ? "modules" : null);

/** The text of the heading whose anchor is `anchor`, or "". */
export function headingFor(markdown, anchor) {
  for (const m of markdown.matchAll(/^#{1,6}\s+(.+?)\s*$/gm)) if (slug(m[1]) === anchor) return m[1].replace(/[*_`]/g, "").trim();
  return "";
}

/** The anchor ids GitHub-style markdown and Learn give headings: lower-case, punctuation dropped, spaces to dashes. */
export function slug(text) {
  return text
    .toLowerCase()
    .replace(/`|\*|_{2}/g, "")
    .replace(/\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/[^\p{L}\p{N}\s-]/gu, "")
    .trim()
    .replace(/\s+/g, "-");
}

/** Heading anchors of a fetched markdown page. */
export function anchorsOf(markdown) {
  const out = new Set();
  for (const m of markdown.matchAll(/^#{1,6}\s+(.+?)\s*$/gm)) out.add(slug(m[1]));
  for (const m of markdown.matchAll(/(?:id|name)=["']([^"']+)["']/g)) out.add(m[1].toLowerCase());
  return out;
}

// ---------------------------------------------------------------- Learn MCP client (streamable HTTP, JSON-RPC)

/** A minimal MCP client over streamable HTTP: initialize once, then tools/call. `fetchImpl` is injectable. */
export function learnMcp({ endpoint = MCP_ENDPOINT, fetchImpl = fetch, timeoutMs = 30_000 } = {}) {
  let session = null;
  let id = 0;
  async function post(body, { notification = false } = {}) {
    const headers = { "content-type": "application/json", accept: "application/json, text/event-stream" };
    if (session) headers["mcp-session-id"] = session;
    const response = await fetchImpl(endpoint, { method: "POST", headers, body: JSON.stringify(body), signal: AbortSignal.timeout(timeoutMs) });
    if (!response.ok && response.status !== 202) throw Object.assign(new Error(`MCP HTTP ${response.status}`), { status: response.status, retryAfterMs: retryAfterMs(response.headers.get("retry-after")) });
    session = response.headers.get("mcp-session-id") ?? session;
    if (notification) return null;
    const text = await response.text();
    const type = response.headers.get("content-type") ?? "";
    // An SSE response carries the JSON-RPC message in "data:" lines.
    const json = type.includes("text/event-stream")
      ? text.split("\n").filter((l) => l.startsWith("data:")).map((l) => JSON.parse(l.slice(5))).find((m) => m.id === body.id)
      : JSON.parse(text);
    if (!json) throw new Error("MCP: no response");
    if (json.error) throw new Error("MCP error " + json.error.code + ": " + json.error.message);
    return json.result;
  }
  let ready = null;
  const init = () =>
    (ready ??= (async () => {
      await post({ jsonrpc: "2.0", id: ++id, method: "initialize", params: { protocolVersion: "2025-06-18", capabilities: {}, clientInfo: { name: "course-link-check", version: "1.0.0" } } });
      await post({ jsonrpc: "2.0", method: "notifications/initialized" }, { notification: true });
    })().catch((e) => {
      ready = null;
      throw e;
    }));
  return {
    /** The text of a tool result. */
    async call(name, args) {
      await init();
      const result = await post({ jsonrpc: "2.0", id: ++id, method: "tools/call", params: { name, arguments: args } });
      const text = (result?.content ?? []).filter((c) => c.type === "text").map((c) => c.text).join("\n");
      if (result?.isError) throw new Error("tool error: " + text.slice(0, 200));
      return text;
    },
  };
}

// ---------------------------------------------------------------- checks

/**
 * One Learn link: exists (microsoft_docs_fetch), not moved (HEAD without following redirects, locale changes ignored),
 * and its #anchor is a heading of the page. A 429 or 5xx HEAD is retried (honouring Retry-After); a HEAD that still
 * fails, or answers with anything but 2xx or 3xx, leaves the move unchecked: the link is `unverified`, never `ok`.
 *
 * Silent moves are `moved`, with the page's actual title: a retired page that Learn serves as another page (its title
 * does not fit the link text or the title recorded in `titles`), a training URL that now shows another kind of page
 * (a module URL showing a learning path), and a redirect into another section (training to docs, another module).
 */
export async function checkLearn(link, { mcp, fetchImpl = fetch, retry = withRetry, headGate = OPEN_GATE, retryHead = retry, titles = {} } = {}) {
  const url = new URL(link.url);
  const anchor = decodeURIComponent(url.hash.slice(1)).toLowerCase();
  url.hash = "";
  // The fetch tool answers "could not be retrieved (possibly a 404 or network error)" for a missing page and for a
  // network problem alike, and an empty answer or an error can be transient: all of them are retried. A link is
  // dead only when the answer is still "not found" and the page itself answers 404 or 410; otherwise it is unverified.
  let page;
  try {
    page = await retry(async () => {
      const text = await mcp.call("microsoft_docs_fetch", { url: url.toString() });
      if (!text.trim()) throw new Error("empty answer from microsoft_docs_fetch");
      if (text.length < 400 && NOT_FOUND.test(text)) throw Object.assign(new Error(text.trim().slice(0, 160)), { notFound: true });
      return text;
    });
  } catch (e) {
    if (!e.notFound) return { ...link, status: "unverified", canonical: null, detail: "microsoft_docs_fetch failed (" + e.message + "); not checked" };
    const confirmed = await confirmNotFound(url.toString(), { fetchImpl, retry });
    if (confirmed) return { ...link, status: "dead", detail: e.message + " (HTTP " + confirmed + ")" };
    return { ...link, status: "unverified", canonical: null, detail: "microsoft_docs_fetch could not retrieve the page, but it does not answer 404; not checked" };
  }
  let canonical = null;
  let unverified = null;
  let head = null;
  try {
    head = await retryHead(() =>
      headGate.run(async () => {
        const r = await fetchImpl(url.toString(), { method: "HEAD", redirect: "manual" });
        if (r.status === 429) headGate.slow();
        return throwIfTransient(r);
      }),
    );
    if (head.status < 200 || head.status >= 400) unverified = "HEAD answered HTTP " + head.status;
  } catch (e) {
    unverified = "HEAD failed (" + e.message + ")";
  }
  const location = head && head.status >= 300 && head.status < 400 ? head.headers.get("location") : null;
  if (location) {
    const target = new URL(location, url).toString();
    if (!samePage(target, url.toString())) canonical = target.replace(/\?.*$/, "") + (anchor ? "#" + anchor : "");
  }
  const title = pageTitle(page);
  const moved = (why, target = null) => ({ ...link, status: "moved", canonical: target, title, detail: why + (title ? '; the page is now "' + title + '"' : "") });
  const bare = url.toString();
  if (canonical && learnSection(canonical) !== learnSection(bare)) return moved("redirects into another section (" + learnSection(bare) + " → " + learnSection(canonical) + ")", canonical);
  const kind = learnSection(bare).startsWith("training/") ? learnSection(bare).split("/")[1] : null;
  const shows = trainingKind(page);
  if (kind && shows && kind !== shows) return moved("a training " + kind.replace(/s$/, "") + " URL that shows a " + (shows === "paths" ? "learning path" : "module"));
  const notice = retiredNotice(page);
  if (notice) return moved('the page says it is retired ("' + notice.slice(0, 120) + '")');
  const expected = titles[bare] ?? titles[bare.replace(/\/$/, "")] ?? titles[bare + "/"];
  // A link to a section names the section: its heading counts as well as the page title.
  const section = anchor ? headingFor(page, anchor) : "";
  if (!titleFits(title, { text: link.text, expected }) && !(section && !expected && titleFits(section, { text: link.text }))) return moved(expected ? 'the title is not the recorded "' + expected + '"' : 'the title does not match the link text "' + link.text + '"');
  if (anchor && !anchorsOf(page).has(anchor)) return { ...link, status: "anchor-missing", canonical, detail: "#" + anchor + " is not a heading of the page" };
  if (unverified) return { ...link, status: "unverified", canonical: null, detail: unverified + "; the page exists, a move is not checked" };
  return { ...link, status: canonical ? "redirect" : "ok", canonical };
}

/** The page answers 404 or 410 over HTTP (following redirects): returns that status, or null when it does not. */
export async function confirmNotFound(href, { fetchImpl = fetch, retry = withRetry } = {}) {
  try {
    const r = await retry(async () => throwIfTransient(await fetchImpl(href, { method: "GET", redirect: "follow" })));
    return r.status === 404 || r.status === 410 ? r.status : null;
  } catch {
    return null;
  }
}

/** Hosts that only sign people in: a redirect to one says the page needs an account, not that it moved. */
export const SIGN_IN_HOSTS = new Set(["login.microsoftonline.com", "login.microsoft.com", "login.live.com", "login.windows.net", "account.live.com", "sts.windows.net", "accounts.google.com"]);

/**
 * A sign-in page: a sign-in host, GitHub's /login or /session, or a path such as /login, /signin or /oauth2/authorize.
 * A link that redirects there opens for signed-in readers; the sign-in page is never a replacement for it.
 */
export function isSignIn(href) {
  let u;
  try {
    u = new URL(href);
  } catch {
    return false;
  }
  const host = u.hostname.toLowerCase();
  if (SIGN_IN_HOSTS.has(host)) return true;
  if ((host === "github.com" || host === "www.github.com") && /^\/(login|session|sessions)(\/|$)/i.test(u.pathname)) return true;
  return /(^|\/)(login|log-in|signin|sign-in|sign_in|oauth2(\/v2\.0)?\/authorize)(\/|$)/i.test(u.pathname);
}

/** Any other host: HEAD, then GET when HEAD is refused, following redirects. */
export async function checkHttp(link, { fetchImpl = fetch, retry = withRetry } = {}) {
  const attempt = async () => {
    let r = await fetchImpl(link.url, { method: "HEAD", redirect: "follow" });
    if ([403, 405, 501].includes(r.status)) r = await fetchImpl(link.url, { method: "GET", redirect: "follow" });
    return throwIfTransient(r);
  };
  try {
    const r = await retry(attempt);
    if (r.status >= 400) return { ...link, status: "dead", detail: "HTTP " + r.status };
    // aka.ms is a redirect service: following it is its purpose, not a moved page.
    const moved = r.url && !samePage(r.url, link.url) && new URL(link.url).host !== "aka.ms";
    // A redirect to a sign-in page: the link works for signed-in readers and is never rewritten to the sign-in URL.
    if (moved && isSignIn(r.url) && !isSignIn(link.url))
      return { ...link, status: "sign-in", canonical: null, detail: "redirects to a sign-in page (" + new URL(r.url).host + new URL(r.url).pathname + "); it opens for signed-in readers, so it is not rewritten: check by hand that it should not be public" };
    return { ...link, status: moved ? "redirect" : "ok", canonical: moved ? r.url : null };
  } catch (e) {
    return { ...link, status: "error", detail: e.message };
  }
}

/** For a dead Learn page: the best replacement from microsoft_docs_search, or null when no result is close enough. */
export async function proposeReplacement(link, { mcp, retry = withRetry }) {
  const query = [link.heading, link.text].filter(Boolean).join(" ").replace(/[#*`]/g, "").trim() || link.url;
  const text = await retry(() => mcp.call("microsoft_docs_search", { query }));
  let results = [];
  try {
    const parsed = JSON.parse(text);
    results = Array.isArray(parsed) ? parsed : (parsed.results ?? []);
  } catch {
    return null;
  }
  const words = (s) => new Set(String(s).toLowerCase().match(/[\p{L}\p{N}]{3,}/gu) ?? []);
  const want = words(link.text + " " + link.heading);
  let best = null;
  for (const r of results) {
    const url = r.contentUrl ?? r.url;
    if (!url || !url.includes(LEARN_HOST) || (isClassic(url) && !isClassic(link.url))) continue;
    const have = words(r.title);
    const overlap = [...want].filter((w) => have.has(w)).length / Math.max(1, Math.min(want.size, have.size));
    if (!best || overlap > best.score) best = { url: url.replace(/#.*$/, ""), title: r.title, score: overlap };
  }
  // Confident only when most title words match what the lesson says about the link.
  return best && best.score >= 0.5 ? best : null;
}

/** Check links with a small concurrency limit; identical URLs are checked once. */
export async function checkAll(links, { allow = [], mcp, fetchImpl = fetch, retry = withRetry, retryHead = headRetry, headGate = createGate(), concurrency = 4, titles = {} } = {}) {
  const byUrl = new Map();
  for (const l of links) if (!byUrl.has(l.url)) byUrl.set(l.url, l);
  const results = new Map();
  const queue = [...byUrl.values()];
  const worker = async () => {
    for (let link; (link = queue.shift()); ) {
      const host = new URL(link.url).host;
      if (allow.some((h) => host === h || host.endsWith("." + h))) results.set(link.url, { ...link, status: "skipped", detail: "allowlisted host" });
      else if (host === LEARN_HOST) results.set(link.url, await checkLearn(link, { mcp, fetchImpl, retry, retryHead, headGate, titles }).catch((e) => ({ ...link, status: "error", detail: e.message })));
      else results.set(link.url, await checkHttp(link, { fetchImpl, retry }));
    }
  };
  await Promise.all(Array.from({ length: concurrency }, worker));
  return links.map((l) => ({ ...results.get(l.url), file: l.file, line: l.line, heading: l.heading, text: l.text }));
}

/** A page of the classic Foundry documentation: kept for older portals, never a target the checker picks on its own. */
export const isClassic = (href) => /\/foundry-classic(\/|$)/i.test(new URL(href).pathname);

/**
 * What --fix may rewrite on its own: moved pages whose redirect stays out of the classic documentation and isn't a
 * sign-in page. A redirect
 * from a current page into `foundry-classic` is left for a person to choose (`manual`), with the classic target named.
 */
export function planFixes(results) {
  const fixes = [], manual = [];
  for (const r of results.filter((x) => x.status === "redirect" && x.canonical)) {
    if (isSignIn(r.canonical) && !isSignIn(r.url)) manual.push({ file: r.file, line: r.line, from: r.url, to: r.canonical, reason: "redirects to a sign-in page; never rewritten to it" });
    else if (isClassic(r.canonical) && !isClassic(r.url)) manual.push({ file: r.file, line: r.line, from: r.url, to: r.canonical, reason: "redirects to the classic documentation; choose the current page by hand" });
    else fixes.push(r);
  }
  return { fixes, manual };
}

export const FAILING = new Set(["dead", "moved", "anchor-missing", "error"]);

/** Rewrite one URL to another in a file, only inside markdown link targets. Returns the number of replacements. */
export function rewriteLink(path, from, to) {
  const text = readFileSync(path, "utf8");
  const escaped = from.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  let count = 0;
  const next = text.replace(new RegExp("(\\]\\(|<)" + escaped + "(?=[)>])", "g"), (_, open) => (count++, open + to));
  if (count) writeFileSync(path, next);
  return count;
}

/** Statuses the nightly issue lists: links that need a person, because --fix couldn't (or mustn't) repair them. */
export const ISSUE_STATUSES = new Set(["dead", "moved", "anchor-missing", "sign-in"]);

/**
 * The URLs that are expected to redirect to a sign-in page, such as the README's "Report a problem" link to GitHub's
 * Issues chooser. A sign-in redirect for one of these shows in the run log but not on the nightly issue. Each entry is
 * one exact, normalised URL, matched in full: no prefixes, patterns or wildcards. A sign-in redirect for any other URL
 * goes on the nightly issue for a person to check. Neither fails the run.
 */
export const KNOWN_SIGN_IN = new Set([
  // README.md: "Report a problem" opens GitHub's new-issue chooser, which needs a GitHub account.
  "https://github.com/IcodeNet/langchain-langgraph-course/issues/new/choose",
]);

/**
 * The nightly issue's body for a --fix report, or "" when nothing needs a person. It lists dead, moved and
 * anchor-missing links with no confident replacement, links that now redirect to a sign-in page (which --fix never
 * rewrites, and which may have stopped being public) unless KNOWN_SIGN_IN expects it, and the redirects --fix left for a
 * person (`manual`).
 */
export function issueBody(report) {
  const proposals = report.proposals ?? [];
  const expected = (x) => x.status === "sign-in" && KNOWN_SIGN_IN.has(x.url);
  const open = (report.results ?? []).filter((x) => ISSUE_STATUSES.has(x.status) && !expected(x) && !proposals.some((p) => p.from === x.url && p.to));
  const manual = report.manual ?? [];
  if (!open.length && !manual.length) return "";
  const line = (x) => {
    const where = `${x.file}:${x.line}, under "${x.heading}"`;
    if (x.status === "sign-in") return `- sign-in: ${x.url} (${where}); ${x.detail ?? "redirects to a sign-in page; check by hand that it should not be public"}`;
    return `- ${x.status}: ${x.url} (${where})${x.title && x.status === "moved" ? ` — now "${x.title}"` : ""}`;
  };
  const lines = [...open.map(line), ...manual.map((m) => `- not rewritten: ${m.from} → ${m.to} (${m.file}:${m.line}); ${m.reason ?? "choose the current page by hand"}`)];
  return "The nightly link sweep found links it could not repair with confidence:\n\n" + lines.join("\n");
}

export function summary(results) {
  const counts = {};
  for (const r of results) counts[r.status] = (counts[r.status] ?? 0) + 1;
  const lines = [`Checked ${results.length} links (${new Set(results.map((r) => r.url)).size} unique): ` + Object.entries(counts).map(([k, v]) => `${v} ${k}`).join(", ")];
  for (const r of results.filter((r) => r.status !== "ok" && r.status !== "skipped"))
    lines.push(`- ${r.status}: ${r.url} (${relative(ROOT, r.file || ROOT)}:${r.line})${r.canonical ? " → " + r.canonical : ""}${r.detail ? " — " + r.detail : ""}`);
  return lines.join("\n");
}

// ---------------------------------------------------------------- CLI

async function main(argv) {
  const arg = (name) => {
    const i = argv.indexOf(name);
    return i < 0 ? undefined : argv[i + 1];
  };
  const files = arg("--files")
    ? arg("--files").split(",").filter(Boolean).map((f) => resolve(ROOT, f)).filter((f) => f.endsWith(".md") && existsSync(f))
    : courseFiles();
  const allowFile = join(ROOT, "scripts", "link-allowlist.json");
  const allow = existsSync(allowFile) ? JSON.parse(readFileSync(allowFile, "utf8")).hosts ?? [] : [];
  // Expected page titles, for links whose text says something else on purpose: {"<url>": "<page title>"}.
  const titlesFile = join(ROOT, "scripts", "link-titles.json");
  const titles = existsSync(titlesFile) ? JSON.parse(readFileSync(titlesFile, "utf8")).titles ?? {} : {};
  const links = files.flatMap((f) => extractLinks(readFileSync(f, "utf8"), f));
  const mcp = learnMcp();
  const results = await checkAll(links, { allow, mcp, titles });
  const report = { checkedAt: new Date().toISOString(), files: files.map((f) => relative(ROOT, f)), results: results.map((r) => ({ ...r, file: relative(ROOT, r.file) })), fixes: [], manual: [], proposals: [] };
  if (argv.includes("--fix")) {
    const plan = planFixes(results);
    report.manual = plan.manual.map((m) => ({ ...m, file: relative(ROOT, m.file) }));
    for (const r of plan.fixes) {
      const n = rewriteLink(r.file, r.url, r.canonical);
      if (n) report.fixes.push({ file: relative(ROOT, r.file), from: r.url, to: r.canonical });
    }
    // A dead or silently moved Learn page: propose a replacement from search, never the page it moved to.
    for (const r of results.filter((r) => ["dead", "moved"].includes(r.status) && new URL(r.url).host === LEARN_HOST)) {
      const best = await proposeReplacement(r, { mcp }).catch(() => null);
      if (best) {
        rewriteLink(r.file, r.url, best.url);
        report.proposals.push({ file: relative(ROOT, r.file), line: r.line, from: r.url, to: best.url, title: best.title, confident: true });
      } else report.proposals.push({ file: relative(ROOT, r.file), line: r.line, from: r.url, to: null, confident: false });
    }
  }
  const out = arg("--report");
  if (out) writeFileSync(resolve(out), JSON.stringify(report, null, 2) + "\n");
  console.log(summary(results));
  if (results.length === 0) console.log("No external links in the checked files.");
  process.exitCode = results.some((r) => FAILING.has(r.status)) ? 1 : 0;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) await main(process.argv.slice(2));
