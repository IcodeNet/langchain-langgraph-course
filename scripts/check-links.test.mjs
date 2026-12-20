// Unit tests for the link checker, with the Learn MCP server and HTTP mocked. Nothing here touches the network.
import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { FAILING, OPEN_GATE, isClassic, isSignIn, issueBody, KNOWN_SIGN_IN, planFixes, retiredNotice, anchorsOf, checkAll, checkHttp, checkLearn, createGate, learnSection, pageTitle, titleFits, titleWords, extractLinks, learnMcp, proposeReplacement, retryAfterMs, rewriteLink, samePage, slug, withRetry } from "./check-links.mjs";

const noWait = (fn) => withRetry(fn, { attempts: 3, wait: async () => {} });
const response = (status, { headers = {}, body = "", url = "" } = {}) => ({
  status,
  ok: status >= 200 && status < 300,
  url,
  headers: { get: (k) => headers[k.toLowerCase()] ?? null },
  text: async () => body,
});
/** A fake Learn MCP client: pages by URL, search results by query substring. */
const fakeMcp = (pages, search = []) => ({
  calls: [],
  async call(name, args) {
    this.calls.push([name, args]);
    if (name === "microsoft_docs_fetch") return pages[args.url] ?? "The provided URL points to a page that could not be retrieved (possibly a 404 or network error).";
    if (name === "microsoft_docs_search") return JSON.stringify({ results: search });
    throw new Error("unknown tool");
  },
});
const PAGE = "# Service limits\n\nIntro.\n\n## Index limits\n\nText.\n\n## Throttling limits\n";

test("links are collected from markdown targets and angle brackets, with the heading above, outside code fences", () => {
  const md = "# Lesson\n\nSee [limits](https://learn.microsoft.com/azure/search/limits#index-limits).\n\n## Further reading\n\n- <https://aka.ms/x>\n\n```\n[not](https://example.com/in-code)\n```\n";
  assert.deepEqual(extractLinks(md, "a.md").map((l) => [l.url, l.heading, l.line]), [
    ["https://learn.microsoft.com/azure/search/limits#index-limits", "Lesson", 3],
    ["https://aka.ms/x", "Further reading", 7],
  ]);
});

test("slugs and anchors follow heading text", () => {
  assert.equal(slug("Index limits"), "index-limits");
  assert.equal(slug("Call the `retrieve` action (preview)"), "call-the-retrieve-action-preview");
  assert.ok(anchorsOf(PAGE).has("throttling-limits"));
  assert.ok(samePage("https://learn.microsoft.com/en-us/azure/search/x/", "https://learn.microsoft.com/azure/search/x"));
  assert.ok(!samePage("https://learn.microsoft.com/en-us/azure/search/x", "https://learn.microsoft.com/en-us/azure/search/y"));
});

test("a Learn page that exists, with a heading anchor, is ok; a locale-only redirect is not a move", async () => {
  const mcp = fakeMcp({ "https://learn.microsoft.com/azure/search/limits": PAGE });
  const fetchImpl = async () => response(301, { headers: { location: "https://learn.microsoft.com/en-us/azure/search/limits" } });
  const r = await checkLearn({ url: "https://learn.microsoft.com/azure/search/limits#index-limits" }, { mcp, fetchImpl, retry: noWait });
  assert.equal(r.status, "ok");
  assert.deepEqual(mcp.calls[0], ["microsoft_docs_fetch", { url: "https://learn.microsoft.com/azure/search/limits" }]);
});

test("a moved Learn page is reported with its canonical URL, keeping the anchor", async () => {
  const mcp = fakeMcp({ "https://learn.microsoft.com/en-us/azure/search/old": PAGE });
  const fetchImpl = async () => response(301, { headers: { location: "/en-us/azure/search/new?view=x" } });
  const r = await checkLearn({ url: "https://learn.microsoft.com/en-us/azure/search/old#index-limits" }, { mcp, fetchImpl, retry: noWait });
  assert.equal(r.status, "redirect");
  assert.equal(r.canonical, "https://learn.microsoft.com/en-us/azure/search/new#index-limits");
});

test("a dead Learn page and a missing anchor fail", async () => {
  const mcp = fakeMcp({ "https://learn.microsoft.com/en-us/azure/search/limits": PAGE });
  const fetchImpl = async (url, { method }) => (method === "GET" && url.endsWith("/gone") ? response(404) : response(200));
  assert.equal((await checkLearn({ url: "https://learn.microsoft.com/en-us/azure/search/gone" }, { mcp, fetchImpl, retry: noWait })).status, "dead");
  const missing = await checkLearn({ url: "https://learn.microsoft.com/en-us/azure/search/limits#nope" }, { mcp, fetchImpl, retry: noWait });
  assert.equal(missing.status, "anchor-missing");
});

test("a 429 HEAD on a Learn page is retried after its Retry-After, and the 301 it then answers is a move", async () => {
  const mcp = fakeMcp({ "https://learn.microsoft.com/en-us/azure/search/old": PAGE });
  const heads = [];
  const fetchImpl = async () => {
    heads.push("HEAD");
    return heads.length === 1 ? response(429, { headers: { "retry-after": "7" } }) : response(301, { headers: { location: "/en-us/azure/search/new" } });
  };
  const waits = [];
  const retry = (fn) => withRetry(fn, { attempts: 3, baseMs: 100, wait: async (ms) => waits.push(ms) });
  const r = await checkLearn({ url: "https://learn.microsoft.com/en-us/azure/search/old" }, { mcp, fetchImpl, retry });
  assert.deepEqual([r.status, r.canonical, heads.length, waits], ["redirect", "https://learn.microsoft.com/en-us/azure/search/new", 2, [7000]]);
});

test("a Learn HEAD that keeps failing with 5xx, or cannot connect, is unverified, never ok", async () => {
  const mcp = fakeMcp({ "https://learn.microsoft.com/en-us/azure/search/limits": PAGE });
  let heads = 0;
  const busy = await checkLearn({ url: "https://learn.microsoft.com/en-us/azure/search/limits" }, { mcp, fetchImpl: async () => (heads++, response(503)), retry: noWait });
  assert.deepEqual([busy.status, busy.canonical, heads], ["unverified", null, 3]);
  assert.match(busy.detail, /HTTP 503/);
  const offline = await checkLearn({ url: "https://learn.microsoft.com/en-us/azure/search/limits" }, { mcp, fetchImpl: async () => { throw new Error("ECONNRESET"); }, retry: noWait });
  assert.equal(offline.status, "unverified");
  const refused = await checkLearn({ url: "https://learn.microsoft.com/en-us/azure/search/limits" }, { mcp, fetchImpl: async () => response(403), retry: noWait });
  assert.equal(refused.status, "unverified");
  // A missing anchor is still reported: the page text is known even when the HEAD is not.
  const anchor = await checkLearn({ url: "https://learn.microsoft.com/en-us/azure/search/limits#nope" }, { mcp, fetchImpl: async () => response(503), retry: noWait });
  assert.equal(anchor.status, "anchor-missing");
});

test("Learn HEADs go through a gate: one at a time, spaced, and slower after a 429", async () => {
  let clock = 0;
  const waits = [];
  const gate = createGate({ spacingMs: 250, maxMs: 1000, now: () => clock, wait: async (ms) => (waits.push(ms), (clock += ms)) });
  let running = 0, peak = 0;
  const mcp = fakeMcp({ "https://learn.microsoft.com/en-us/a": PAGE, "https://learn.microsoft.com/en-us/b": PAGE, "https://learn.microsoft.com/en-us/c": PAGE });
  let heads = 0;
  const fetchImpl = async () => {
    peak = Math.max(peak, ++running);
    await new Promise((r) => setImmediate(r));
    running--;
    return ++heads === 1 ? response(429) : response(200);
  };
  const links = ["a", "b", "c"].map((p, i) => ({ url: "https://learn.microsoft.com/en-us/" + p, file: "x.md", line: i + 1 }));
  const results = await checkAll(links, { mcp, fetchImpl, retry: noWait, retryHead: noWait, headGate: gate, concurrency: 3 });
  assert.deepEqual(results.map((r) => r.status), ["ok", "ok", "ok"]);
  assert.equal(peak, 1, "never two HEADs at once");
  assert.equal(gate.spacingMs, 500, "a 429 doubles the spacing");
  assert.deepEqual(waits, [500, 500, 500], "the retry and the next two HEADs wait the slower spacing");
  for (let i = 0; i < 5; i++) gate.slow();
  assert.equal(gate.spacingMs, 1000, "capped");
});

test("Retry-After is read as seconds or an HTTP date, capped at one minute", () => {
  assert.equal(retryAfterMs("3"), 3000);
  assert.equal(retryAfterMs(new Date(10_000).toUTCString(), 4_000), 6000);
  assert.equal(retryAfterMs("3600"), 60_000);
  assert.equal(retryAfterMs(null), null);
  assert.equal(retryAfterMs("soon"), null);
});

test("other hosts: HEAD follows redirects, GET when HEAD is refused, 404 is dead, aka.ms redirects are expected", async () => {
  const seen = [];
  const fetchImpl = async (url, { method }) => {
    seen.push(method + " " + url);
    if (url.includes("refuses-head") && method === "HEAD") return response(405);
    if (url.includes("missing")) return response(404, { url });
    if (url.includes("moved")) return response(200, { url: "https://example.com/new-home" });
    if (url.startsWith("https://aka.ms")) return response(200, { url: "https://learn.microsoft.com/en-us/somewhere" });
    return response(200, { url });
  };
  assert.equal((await checkHttp({ url: "https://example.com/refuses-head" }, { fetchImpl, retry: noWait })).status, "ok");
  assert.ok(seen.includes("GET https://example.com/refuses-head"));
  assert.equal((await checkHttp({ url: "https://example.com/missing" }, { fetchImpl, retry: noWait })).status, "dead");
  const moved = await checkHttp({ url: "https://example.com/moved" }, { fetchImpl, retry: noWait });
  assert.deepEqual([moved.status, moved.canonical], ["redirect", "https://example.com/new-home"]);
  assert.equal((await checkHttp({ url: "https://aka.ms/link" }, { fetchImpl, retry: noWait })).status, "ok");
});

test("transient errors are retried with backoff; a 503 that persists is an error, not dead", async () => {
  const waits = [];
  let calls = 0;
  const value = await withRetry(async () => {
    if (++calls < 3) throw new Error("flaky");
    return "done";
  }, { attempts: 3, baseMs: 100, wait: async (ms) => waits.push(ms) });
  assert.deepEqual([value, waits], ["done", [100, 200]]);
  const r = await checkHttp({ url: "https://example.com/busy" }, { fetchImpl: async () => response(503), retry: noWait });
  assert.equal(r.status, "error");
});

test("allowlisted hosts are skipped and identical URLs are checked once", async () => {
  const mcp = fakeMcp({ "https://learn.microsoft.com/en-us/a": PAGE });
  let fetches = 0;
  const fetchImpl = async () => (fetches++, response(200));
  const links = [
    { url: "https://portal.azure.com/#home", file: "a.md", line: 1 },
    { url: "https://learn.microsoft.com/en-us/a", file: "a.md", line: 2 },
    { url: "https://learn.microsoft.com/en-us/a", file: "b.md", line: 9 },
  ];
  const results = await checkAll(links, { allow: ["portal.azure.com"], mcp, fetchImpl, retry: noWait, retryHead: noWait, headGate: OPEN_GATE });
  assert.deepEqual(results.map((r) => [r.status, r.file]), [["skipped", "a.md"], ["ok", "a.md"], ["ok", "b.md"]]);
  assert.equal(mcp.calls.length, 1);
  assert.equal(fetches, 1);
});

test("a dead page gets a replacement only when the search result's title matches the lesson context", async () => {
  const link = { url: "https://learn.microsoft.com/en-us/azure/search/gone", text: "Service limits", heading: "Further reading" };
  const good = fakeMcp({}, [{ title: "Service limits in Azure AI Search", contentUrl: "https://learn.microsoft.com/azure/search/search-limits-quotas-capacity#index-limits" }]);
  assert.equal((await proposeReplacement(link, { mcp: good, retry: noWait })).url, "https://learn.microsoft.com/azure/search/search-limits-quotas-capacity");
  assert.deepEqual(good.calls[0], ["microsoft_docs_search", { query: "Further reading Service limits" }]);
  const weak = fakeMcp({}, [{ title: "Create a storage account", contentUrl: "https://learn.microsoft.com/azure/storage/x" }]);
  assert.equal(await proposeReplacement(link, { mcp: weak, retry: noWait }), null);
});

test("rewrites touch markdown link targets only", () => {
  const dir = mkdtempSync(join(tmpdir(), "links-"));
  const file = join(dir, "a.md");
  writeFileSync(file, "[x](https://learn.microsoft.com/old) and <https://learn.microsoft.com/old> but not https://learn.microsoft.com/old-er\n");
  assert.equal(rewriteLink(file, "https://learn.microsoft.com/old", "https://learn.microsoft.com/new"), 2);
  assert.equal(readFileSync(file, "utf8"), "[x](https://learn.microsoft.com/new) and <https://learn.microsoft.com/new> but not https://learn.microsoft.com/old-er\n");
});

test("the MCP client initializes once, sends the session id, and reads SSE and JSON responses", async () => {
  const sent = [];
  const fetchImpl = async (url, { headers, body }) => {
    const msg = JSON.parse(body);
    sent.push([msg.method, headers["mcp-session-id"] ?? null]);
    if (msg.method === "initialize") return response(200, { headers: { "mcp-session-id": "s1", "content-type": "application/json" }, body: JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: {} }) });
    if (!("id" in msg)) return response(202);
    return response(200, { headers: { "content-type": "text/event-stream" }, body: "event: message\ndata: " + JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: { content: [{ type: "text", text: "# Page" }] } }) + "\n\n" });
  };
  const mcp = learnMcp({ fetchImpl });
  assert.equal(await mcp.call("microsoft_docs_fetch", { url: "u" }), "# Page");
  assert.equal(await mcp.call("microsoft_docs_fetch", { url: "v" }), "# Page");
  assert.deepEqual(sent, [["initialize", null], ["notifications/initialized", "s1"], ["tools/call", "s1"], ["tools/call", "s1"]]);
});

// A retired training module that Learn now serves as a learning path about something else (seen on Learn).
const RETIRED = "![](/en-us/training/achievements/generic-badge.svg)\n\n# Extract insights from visual data on Azure\n\n- Learning Path\n- 8 Modules\n\n" + "Use generative AI and computer vision. ".repeat(20);
const MODULE = "# Create a knowledge mining solution with Azure AI Search\n\n- Module\n- 9 Units\n\n" + "Unlock hidden insights. ".repeat(30);

test("page titles, identifying words and Learn sections", () => {
  assert.equal(pageTitle(RETIRED), "Extract insights from visual data on Azure");
  assert.equal(pageTitle("no heading"), "");
  assert.deepEqual([...titleWords("Get started with Azure AI Search indexes and agents")], []);
  assert.deepEqual([...titleWords("Hybrid ranking with RRF")], ["hybrid", "rank", "rrf"]);
  assert.equal(learnSection("https://learn.microsoft.com/en-us/training/modules/create-azure-cognitive-search-solution/3-unit"), "training/modules/create-azure-cognitive-search-solution");
  assert.equal(learnSection("https://learn.microsoft.com/azure/search/search-limits"), "azure");
});

test("a title fits when it shares an identifying word with the link text, or equals the recorded title", () => {
  assert.ok(titleFits("Reliability in Foundry IQ (Azure AI Search)", { text: "Reliability and the SLA" }));
  // Domain words do not make two pages the same page.
  assert.ok(!titleFits("Agentic retrieval in Azure AI Search", { text: "Azure AI Search semantic ranker" }));
  // Long descriptive link texts fit when one identifying word matches (as found on current course links).
  assert.ok(titleFits("Compaction", { text: "Microsoft Agent Framework: compaction strategies for conversation history" }));
  assert.ok(titleFits("Indexes - Analyze", { text: "Analyze Text (REST API)" }));
  assert.ok(titleFits("Microsoft.Search searchServices", { text: "Bicep and ARM reference: searchServices (disableLocalAuth, authOptions)" }));
  // A title of generic words only is not judged; FAQ reads as its words.
  assert.ok(titleFits("Search indexes in Foundry IQ (Azure AI Search)", { text: "Search indexes in Azure AI Search (field attributes)" }));
  assert.ok(titleFits("Foundry IQ (Azure AI Search) Frequently Asked Questions", { text: "Foundry IQ (Azure AI Search) FAQ: you can't pause a service" }));
  assert.ok(titleFits("Index JSON blobs and files in Foundry IQ", { text: "Index JSON blobs (parsing modes)" }));
  assert.ok(!titleFits("Extract insights from visual data on Azure", { text: "Create an Azure AI Search solution" }));
  // Too little to judge: one identifying word, a bare URL, or no title.
  assert.ok(titleFits("Anything", { text: "here" }));
  assert.ok(titleFits("Anything", { text: "https://learn.microsoft.com/x" }));
  assert.ok(titleFits("", { text: "Create an Azure AI Search solution" }));
  // A recorded title wins over the heuristic, both ways.
  assert.ok(titleFits("Plan a search service", { text: "Capacity", expected: "plan a Search service" }));
  assert.ok(!titleFits("Reliability in Foundry IQ", { text: "Reliability and the SLA", expected: "Reliability in Azure AI Search" }));
});

test("silent moves are reported as moved with the actual title, and they fail the run", async () => {
  const url = "https://learn.microsoft.com/en-us/training/modules/create-azure-cognitive-search-solution/";
  const ok200 = async () => response(200);
  // A retired module served as an unrelated learning path, with HTTP 200 and no redirect.
  const retired = await checkLearn({ url, text: "Create an Azure AI Search solution" }, { mcp: fakeMcp({ [url]: RETIRED }), fetchImpl: ok200, retry: noWait });
  assert.equal(retired.status, "moved");
  assert.equal(retired.title, "Extract insights from visual data on Azure");
  assert.match(retired.detail, /training module URL that shows a learning path; the page is now "Extract insights from visual data on Azure"/);
  assert.ok(FAILING.has("moved"));
  // The same kind of page with a title that does not fit the link text.
  const other = await checkLearn({ url, text: "Train a custom vision model" }, { mcp: fakeMcp({ [url]: MODULE }), fetchImpl: ok200, retry: noWait });
  assert.equal(other.status, "moved");
  assert.match(other.detail, /title does not match the link text "Train a custom vision model"/);
  // A title that fits is ok; a recorded expected title is checked instead of the link text.
  const fits = await checkLearn({ url, text: "Knowledge mining with AI Search" }, { mcp: fakeMcp({ [url]: MODULE }), fetchImpl: ok200, retry: noWait });
  assert.equal(fits.status, "ok");
  const recorded = await checkLearn({ url, text: "Train a custom vision model" }, { mcp: fakeMcp({ [url]: MODULE }), fetchImpl: ok200, retry: noWait, titles: { [url]: "Create a knowledge mining solution with Azure AI Search" } });
  assert.equal(recorded.status, "ok");
});

test("a redirect into another section is a move, not a rewrite; within the section it stays a redirect", async () => {
  const url = "https://learn.microsoft.com/en-us/training/modules/intro-to-azure-search/";
  const mcp = fakeMcp({ [url]: MODULE });
  const toDocs = await checkLearn({ url, text: "Knowledge mining" }, { mcp, fetchImpl: async () => response(301, { headers: { location: "/en-us/azure/search/" } }), retry: noWait });
  assert.deepEqual([toDocs.status, toDocs.canonical], ["moved", "https://learn.microsoft.com/en-us/azure/search/"]);
  assert.match(toDocs.detail, /another section \(training\/modules\/intro-to-azure-search → azure\)/);
  const toModule = await checkLearn({ url, text: "Knowledge mining" }, { mcp, fetchImpl: async () => response(301, { headers: { location: "/en-us/training/modules/other-module/" } }), retry: noWait });
  assert.equal(toModule.status, "moved");
  const docs = "https://learn.microsoft.com/en-us/azure/search/old";
  const within = await checkLearn({ url: docs, text: "Service limits" }, { mcp: fakeMcp({ [docs]: PAGE }), fetchImpl: async () => response(301, { headers: { location: "/en-us/azure/search/new" } }), retry: noWait });
  assert.equal(within.status, "redirect");
});

test("a flaky fetch is retried; an error, timeout or empty answer that persists is unverified, never dead", async () => {
  const url = "https://learn.microsoft.com/en-us/azure/search/introduction-foundry-iq";
  const fetchImpl = async () => response(200);
  // Fails twice (a 503 from the MCP server, then a timeout), then answers: ok.
  let calls = 0;
  const flaky = { call: async () => (++calls === 1 ? Promise.reject(Object.assign(new Error("MCP HTTP 503"), { status: 503 })) : calls === 2 ? Promise.reject(new Error("The operation was aborted due to timeout")) : PAGE) };
  assert.deepEqual([(await checkLearn({ url }, { mcp: flaky, fetchImpl, retry: noWait })).status, calls], ["ok", 3]);
  // An error on every try: unverified, and it does not fail the run.
  const down = { call: async () => Promise.reject(new Error("MCP HTTP 502")) };
  const failed = await checkLearn({ url }, { mcp: down, fetchImpl, retry: noWait });
  assert.equal(failed.status, "unverified");
  assert.match(failed.detail, /MCP HTTP 502/);
  assert.ok(!FAILING.has(failed.status));
  // Empty answers: unverified.
  assert.equal((await checkLearn({ url }, { mcp: { call: async () => "  " }, fetchImpl, retry: noWait })).status, "unverified");
  // "Could not be retrieved" while the page answers 200 over HTTP: a network problem, not a dead page.
  assert.equal((await checkLearn({ url }, { mcp: fakeMcp({}), fetchImpl, retry: noWait })).status, "unverified");
  // The same answer after a flaky first try, with the page answering 404: dead.
  let tries = 0;
  const gone = { call: async () => (++tries === 1 ? Promise.reject(new Error("socket hang up")) : "The provided URL points to a page that could not be retrieved (possibly a 404 or network error).") };
  const dead = await checkLearn({ url }, { mcp: gone, fetchImpl: async (u, { method }) => (method === "GET" ? response(404) : response(200)), retry: noWait });
  assert.deepEqual([dead.status, tries], ["dead", 3]);
  assert.match(dead.detail, /HTTP 404/);
});

test("the MCP client gives up on a request after its timeout", async () => {
  const signals = [];
  const fetchImpl = async (_url, init) => {
    signals.push(init.signal);
    return { ok: true, status: 200, headers: { get: (k) => (k === "content-type" ? "application/json" : null) }, text: async () => JSON.stringify({ jsonrpc: "2.0", id: 1, result: {} }) };
  };
  await learnMcp({ fetchImpl, timeoutMs: 5000 }).call("x", {}).catch(() => {});
  assert.ok(signals.length > 0 && signals.every((s) => s instanceof AbortSignal));
});

test("a link to a section is judged by the section's heading as well as the page title", async () => {
  const url = "https://learn.microsoft.com/en-us/azure/search/search-pagination-page-layout";
  const page = "# Shape search results or modify search results composition in Foundry IQ (Azure AI Search)\n\n## Hit highlighting\n\nText.\n";
  const r = await checkLearn({ url: url + "#hit-highlighting", text: "Hit highlighting" }, { mcp: fakeMcp({ [url]: page }), fetchImpl: async () => response(200), retry: noWait });
  assert.equal(r.status, "ok");
  const wrong = await checkLearn({ url: url + "#hit-highlighting", text: "Train a custom vision model" }, { mcp: fakeMcp({ [url]: page }), fetchImpl: async () => response(200), retry: noWait });
  assert.equal(wrong.status, "moved");
});

test("--fix never rewrites into the classic documentation; it leaves that redirect for a person", () => {
  const results = [
    { status: "redirect", url: "https://learn.microsoft.com/en-us/azure/ai-foundry/openai/how-to/content-filters", canonical: "https://learn.microsoft.com/en-us/azure/foundry-classic/openai/how-to/content-filters", file: "41.md", line: 74 },
    { status: "redirect", url: "https://learn.microsoft.com/en-us/azure/search/old", canonical: "https://learn.microsoft.com/en-us/azure/search/new", file: "24.md", line: 3 },
    { status: "redirect", url: "https://learn.microsoft.com/en-us/azure/foundry-classic/agents/a", canonical: "https://learn.microsoft.com/en-us/azure/foundry-classic/agents/b", file: "60.md", line: 9 },
    { status: "ok", url: "https://learn.microsoft.com/en-us/azure/search/x" },
  ];
  const { fixes, manual } = planFixes(results);
  assert.deepEqual(fixes.map((f) => f.file), ["24.md", "60.md"], "a classic link may follow its own move within classic");
  assert.deepEqual(manual.map((m) => [m.file, m.line, m.to]), [["41.md", 74, "https://learn.microsoft.com/en-us/azure/foundry-classic/openai/how-to/content-filters"]]);
  assert.ok(isClassic("https://learn.microsoft.com/azure/foundry-classic/x") && !isClassic("https://learn.microsoft.com/azure/foundry/x"));
});

test("a redirect to a sign-in page is sign-in, never a rewrite to the sign-in URL", async () => {
  const issues = "https://github.com/IcodeNet/langchain-langgraph-course/issues/new/choose";
  const login = "https://github.com/login?return_to=" + encodeURIComponent(issues);
  const fetchImpl = async (url) => {
    if (url === issues) return response(200, { url: login });
    if (url.includes("portal")) return response(200, { url: "https://login.microsoftonline.com/common/oauth2/v2.0/authorize?client_id=x" });
    if (url === "https://example.com/login") return response(200, { url: "https://example.com/login/v2" });
    return response(200, { url });
  };
  const r = await checkHttp({ url: issues }, { fetchImpl, retry: noWait });
  assert.deepEqual([r.status, r.canonical], ["sign-in", null]);
  assert.match(r.detail, /github\.com\/login/);
  assert.equal((await checkHttp({ url: "https://portal.example.com/" }, { fetchImpl, retry: noWait })).status, "sign-in");
  // A link that is itself a sign-in page may follow its own move.
  const own = await checkHttp({ url: "https://example.com/login" }, { fetchImpl, retry: noWait });
  assert.deepEqual([own.status, own.canonical], ["redirect", "https://example.com/login/v2"]);
  assert.ok(!FAILING.has("sign-in"), "a sign-in redirect doesn't fail the build");
  const { fixes, manual } = planFixes([r, { status: "redirect", url: issues, canonical: login, file: "README.md", line: 73 }]);
  assert.deepEqual(fixes, [], "--fix never rewrites a link to a sign-in page");
  assert.deepEqual(manual.map((m) => [m.file, m.line, m.to]), [["README.md", 73, login]]);
  for (const href of [login, "https://github.com/session", "https://login.microsoftonline.com/common/oauth2/v2.0/authorize", "https://login.live.com/", "https://accounts.google.com/x", "https://example.com/signin?next=/a", "https://example.com/oauth2/authorize"])
    assert.ok(isSignIn(href), href);
  for (const href of [issues, "https://learn.microsoft.com/en-us/entra/identity-platform/v2-oauth2-auth-code-flow", "https://github.com/loginsight", "https://example.com/blog/login-tips", "not a url"])
    assert.ok(!isSignIn(href), href);
});

test("a proposed replacement is never a classic page for a current link", async () => {
  const mcp = fakeMcp({}, [
    { title: "Configure content filters (classic)", contentUrl: "https://learn.microsoft.com/azure/foundry-classic/openai/how-to/content-filters" },
    { title: "Configure content filters", contentUrl: "https://learn.microsoft.com/azure/foundry/guardrails/content-filters" },
  ]);
  const best = await proposeReplacement({ url: "https://learn.microsoft.com/en-us/azure/ai-foundry/openai/how-to/content-filters", text: "Configure content filters", heading: "" }, { mcp, retry: noWait });
  assert.equal(best.url, "https://learn.microsoft.com/azure/foundry/guardrails/content-filters");
});

test("a page retired in place is moved; a page about retiring something else is not", async () => {
  const url = "https://learn.microsoft.com/en-us/credentials/applied-skills/build-search-solutions/";
  const retired = "# Applied Skills: Build search solutions\n\nThis credential has been retired. You can still view it on your profile.\n\n" + "Text. ".repeat(80);
  const r = await checkLearn({ url, text: "Applied Skills: build search solutions" }, { mcp: fakeMcp({ [url]: retired }), fetchImpl: async () => response(200), retry: noWait });
  assert.equal(r.status, "moved");
  assert.match(r.detail, /says it is retired \("This credential has been retired/);
  assert.equal(retiredNotice("# Module\n\nThis module is retired and is no longer available.\n"), "This module is retired and is no longer available");
  // Model retirement guidance mentions retirement far into the page, or of other things.
  const models = "# Model deprecations and retirements\n\n" + "Plan upgrades ahead of time. ".repeat(60) + "\nGPT-4 is retired on a later date.\n";
  assert.equal(retiredNotice(models), null);
  assert.equal(retiredNotice("# Retirement\n\nModels can be retired after a notice period.\n"), null);
});


test("the nightly issue lists sign-in redirects next to dead links, and nothing when nothing needs a person", () => {
  const at = (status, url, extra = {}) => ({ status, url, file: "course/exercises/41/README.md", line: 73, heading: "Further reading", ...extra });
  const report = {
    results: [
      at("ok", "https://learn.microsoft.com/a"),
      at("dead", "https://learn.microsoft.com/gone"),
      at("dead", "https://learn.microsoft.com/replaced"),
      at("moved", "https://learn.microsoft.com/old", { title: "New title" }),
      at("anchor-missing", "https://learn.microsoft.com/page#x"),
      at("sign-in", "https://github.com/IcodeNet/x/issues/new", { detail: "redirects to a sign-in page (github.com/login); check by hand" }),
      at("redirect", "https://example.com/a", { canonical: "https://example.com/b" }),
      at("error", "https://example.com/flaky"),
    ],
    proposals: [{ from: "https://learn.microsoft.com/replaced", to: "https://learn.microsoft.com/new" }],
    manual: [{ file: "README.md", line: 9, from: "https://learn.microsoft.com/c", to: "https://learn.microsoft.com/foundry-classic/c", reason: "redirects to the classic documentation; choose the current page by hand" }],
  };
  assert.equal(
    issueBody(report),
    [
      "The nightly link sweep found links it could not repair with confidence:",
      "",
      '- dead: https://learn.microsoft.com/gone (course/exercises/41/README.md:73, under "Further reading")',
      '- moved: https://learn.microsoft.com/old (course/exercises/41/README.md:73, under "Further reading") — now "New title"',
      '- anchor-missing: https://learn.microsoft.com/page#x (course/exercises/41/README.md:73, under "Further reading")',
      '- sign-in: https://github.com/IcodeNet/x/issues/new (course/exercises/41/README.md:73, under "Further reading"); redirects to a sign-in page (github.com/login); check by hand',
      "- not rewritten: https://learn.microsoft.com/c → https://learn.microsoft.com/foundry-classic/c (README.md:9); redirects to the classic documentation; choose the current page by hand",
    ].join("\n"),
  );
  // A sign-in redirect alone is enough to open the issue.
  assert.match(issueBody({ results: [at("sign-in", "https://portal.example.com/")], proposals: [], manual: [] }), /^- sign-in: https:\/\/portal\.example\.com\/ /m);
  assert.equal(issueBody({ results: [at("ok", "https://a.example/"), at("redirect", "https://b.example/")], proposals: [], manual: [] }), "");
  assert.equal(issueBody({}), "", "a report without results or manual entries has nothing to say");
});

test("a known sign-in link stays out of the nightly issue; any other sign-in result still opens it", () => {
  const chooser = "https://github.com/IcodeNet/langchain-langgraph-course/issues/new/choose";
  assert.ok(KNOWN_SIGN_IN.has(chooser), "README's Report a problem link is expected to ask for sign-in");
  for (const url of KNOWN_SIGN_IN) assert.equal(new URL(url).href, url, "entries are exact, normalised URLs");
  const signIn = (url, line) => ({ status: "sign-in", url, file: "README.md", line, heading: "Report a problem", detail: "redirects to a sign-in page (github.com/login)" });
  // The nightly run: only the expected sign-in redirect, so no issue and no comment.
  assert.equal(issueBody({ results: [signIn(chooser, 73)], proposals: [], manual: [] }), "");
  // The match is exact: the same page with a query, or another repository's chooser, is still reported.
  for (const url of [chooser + "?template=bug.md", "https://github.com/IcodeNet/other/issues/new/choose"])
    assert.match(issueBody({ results: [signIn(url, 9)], proposals: [], manual: [] }), new RegExp("^- sign-in: " + url.replace(/[.?]/g, "\\$&") + " ", "m"));
  // A known URL is only skipped as a sign-in: if it goes dead, the issue lists it.
  assert.match(issueBody({ results: [{ ...signIn(chooser, 73), status: "dead" }], proposals: [], manual: [] }), /^- dead: https:\/\/github\.com\/IcodeNet\/langchain-langgraph-course\/issues\/new\/choose /m);
  // Next to a real finding, the expected one is still left out.
  const body = issueBody({ results: [signIn(chooser, 73), signIn("https://portal.example.com/", 12)], proposals: [], manual: [] });
  assert.ok(body.includes("- sign-in: https://portal.example.com/ ") && !body.includes(chooser), body);
});
