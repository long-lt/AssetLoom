// Zero-dependency CDP browser E2E runner for AssetLoom P1 tests (Node 22 built-in WebSocket + fetch).
// Usage: node browser_e2e_runner.mjs <scenario> <json-config>
import { spawn } from "node:child_process";
import fs from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";

const [scenario, rawCfg] = process.argv.slice(2);
if (!scenario || !rawCfg) {
  console.error("Usage: node browser_e2e_runner.mjs <scenario> <json-config>");
  process.exit(2);
}
const cfg = JSON.parse(rawCfg);

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

function getFreeLoopbackPort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.once("error", reject);
    srv.listen(0, "127.0.0.1", () => {
      const addr = srv.address();
      const port = typeof addr === "object" && addr ? addr.port : 0;
      srv.close((err) => (err ? reject(err) : resolve(port)));
    });
  });
}

function readActivePortFile(userDataDir) {
  const filePath = path.join(userDataDir, "DevToolsActivePort");
  if (!fs.existsSync(filePath)) {
    return { exists: false, content: null, port: null };
  }
  try {
    const content = fs.readFileSync(filePath, "utf8").trim();
    const firstLine = content.split(/\r?\n/)[0]?.trim() || "";
    const parsed = Number.parseInt(firstLine, 10);
    return {
      exists: true,
      content,
      port: Number.isInteger(parsed) && parsed > 0 ? parsed : null,
    };
  } catch (err) {
    return { exists: true, content: `read_error:${String(err)}`, port: null };
  }
}

async function fetchPageTarget(port) {
  try {
    const verResp = await fetch(`http://127.0.0.1:${port}/json/version`, {
      signal: AbortSignal.timeout(1000),
    });
    if (!verResp.ok) return null;
    const listResp = await fetch(`http://127.0.0.1:${port}/json/list`, {
      signal: AbortSignal.timeout(1000),
    });
    if (!listResp.ok) return null;
    const list = await listResp.json();
    return list.find((t) => t.type === "page" && t.webSocketDebuggerUrl) || null;
  } catch {
    return null;
  }
}

async function tryStartBrowserCandidate(binaryPath, userDataDir) {
  const debugPort = await getFreeLoopbackPort();
  const args = [
    "--headless=new",
    `--remote-debugging-port=${debugPort}`,
    "--remote-debugging-address=127.0.0.1",
    `--user-data-dir=${userDataDir}`,
    "--no-sandbox",
    "--disable-gpu",
    "--disable-dev-shm-usage",
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-extensions",
    "--disable-background-networking",
    "--disable-sync",
    "--disable-component-update",
    "--disable-features=EdgeStartupBoost,msEdgeSidebarV2",
    "--metrics-recording-only",
    "--mute-audio",
    "--window-size=1440,900",
    "about:blank",
  ];

  let stdoutBuf = "";
  let stderrBuf = "";
  let exitInfo = null;
  let stderrPort = null;

  const proc = spawn(binaryPath, args, { stdio: ["ignore", "pipe", "pipe"] });
  proc.stdout.on("data", (chunk) => {
    stdoutBuf = (stdoutBuf + chunk.toString("utf8")).slice(-2000);
  });
  proc.stderr.on("data", (chunk) => {
    stderrBuf = (stderrBuf + chunk.toString("utf8")).slice(-2000);
    const m = stderrBuf.match(/DevTools listening on ws:\/\/127\.0\.0\.1:(\d+)\//);
    if (m) {
      stderrPort = Number.parseInt(m[1], 10);
    }
  });
  const exitPromise = new Promise((resolve) => {
    proc.once("exit", (code, signal) => {
      exitInfo = { exitCode: code, signal: signal || null };
      resolve(exitInfo);
    });
    proc.once("error", (err) => {
      exitInfo = { exitCode: null, signal: null, spawnError: String(err) };
      resolve(exitInfo);
    });
  });

  const deadline = Date.now() + 15000;
  while (Date.now() < deadline) {
    if (exitInfo) {
      const activePort = readActivePortFile(userDataDir);
      return {
        ok: false,
        diagnostic: {
          binaryPath,
          args,
          debugPort,
          exitCode: exitInfo.exitCode,
          signal: exitInfo.signal,
          devToolsActivePortExists: activePort.exists,
          devToolsActivePortContent: activePort.content,
          stdoutTail: stdoutBuf.trim(),
          stderrTail: stderrBuf.trim(),
          error: exitInfo.spawnError || `Browser exited before CDP became ready (code=${exitInfo.exitCode}, signal=${exitInfo.signal})`,
        },
      };
    }

    const activePort = readActivePortFile(userDataDir);
    const candidatePorts = [...new Set([debugPort, stderrPort, activePort.port].filter(Boolean))];
    for (const p of candidatePorts) {
      const pageTarget = await fetchPageTarget(p);
      if (pageTarget) {
        return {
          ok: true,
          proc,
          wsUrl: pageTarget.webSocketDebuggerUrl,
          selectedBinary: binaryPath,
          selectedPort: p,
        };
      }
    }
    await Promise.race([exitPromise, sleep(100)]);
  }

  try {
    proc.kill();
  } catch {}
  const activePort = readActivePortFile(userDataDir);
  return {
    ok: false,
    diagnostic: {
      binaryPath,
      args,
      debugPort,
      exitCode: exitInfo?.exitCode ?? null,
      signal: exitInfo?.signal ?? null,
      devToolsActivePortExists: activePort.exists,
      devToolsActivePortContent: activePort.content,
      stdoutTail: stdoutBuf.trim(),
      stderrTail: stderrBuf.trim(),
      error: "Timed out waiting for CDP endpoint (/json/version, DevToolsActivePort, stderr)",
    },
  };
}

async function startBrowser(candidates) {
  const diagnostics = [];
  for (const binaryPath of candidates) {
    const attemptDir = fs.mkdtempSync(path.join(os.tmpdir(), "assetloom-cdp-"));
    const attempt = await tryStartBrowserCandidate(binaryPath, attemptDir);
    if (attempt.ok) {
      return { ...attempt, userDataDir: attemptDir };
    }
    diagnostics.push(attempt.diagnostic);
    try {
      fs.rmSync(attemptDir, { recursive: true, force: true });
    } catch {}
  }
  throw new Error(`All browser CDP startup candidates failed:\n${JSON.stringify(diagnostics, null, 2)}`);
}

class CdpClient {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.seq = 0;
    this.pending = new Map();
    this.consoleErrors = [];
    this.ready = new Promise((resolve, reject) => {
      this.ws.addEventListener("open", () => resolve());
      this.ws.addEventListener("error", (e) => reject(e.error || new Error("WebSocket error")));
    });
    this.ws.addEventListener("message", (evt) => {
      const msg = JSON.parse(String(evt.data));
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(msg.error.message || JSON.stringify(msg.error)));
        else resolve(msg.result);
      } else if (msg.method === "Runtime.exceptionThrown") {
        const d = msg.params?.exceptionDetails;
        this.consoleErrors.push(d?.exception?.description || d?.text || "Runtime exception");
      } else if (msg.method === "Runtime.consoleAPICalled" && msg.params?.type === "error") {
        const txt = (msg.params.args || []).map((a) => a.value ?? a.description ?? "").join(" ");
        this.consoleErrors.push(`console.error: ${txt}`);
      }
    });
  }

  async send(method, params = {}) {
    await this.ready;
    const id = ++this.seq;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  async eval(expression) {
    const res = await this.send("Runtime.evaluate", {
      expression,
      awaitPromise: true,
      returnByValue: true,
    });
    if (res.exceptionDetails) {
      throw new Error(`JS error: ${res.exceptionDetails.exception?.description || res.exceptionDetails.text}`);
    }
    return res.result?.value;
  }

  async waitFor(expression, label, timeoutMs = 15000) {
    const deadline = Date.now() + timeoutMs;
    let lastVal;
    while (Date.now() < deadline) {
      lastVal = await this.eval(expression);
      if (lastVal) return lastVal;
      await sleep(100);
    }
    const diag = await this.eval(
      "({ href: location.href, ready: document.readyState, text: document.body ? document.body.innerText.slice(0, 800) : '', html: document.body ? document.body.innerHTML.slice(0, 400) : '' })"
    ).catch((e) => ({ err: String(e) }));
    throw new Error(
      `Timed out waiting for ${label} (last=${JSON.stringify(lastVal)}). Diag=${JSON.stringify(diag)}. Errors=${JSON.stringify(this.consoleErrors)}`
    );
  }

  async close() {
    try {
      this.ws.close();
    } catch {}
  }
}

async function runJobsFlow(cdp) {
  await cdp.send("Page.navigate", { url: cfg.url });
  await cdp.waitFor("document.readyState === 'complete'", "document ready");
  await cdp.waitFor("document.body.innerText.includes('SSE: Đang kết nối')", "SSE connected");
  await cdp.waitFor(
    "document.querySelectorAll('[data-testid^=\"job-row-\"]').length === 20",
    "bounded page 1 (20 rows)",
  );
  const heading1 = await cdp.eval("document.body.innerText");
  if (!heading1.includes("(20/25)")) {
    throw new Error("Expected job heading to show bounded count (20/25)");
  }

  // Page 2 shows remaining 5 jobs including the legacy failed inpaint job and running page-2 SSE target
  await cdp.eval("document.querySelector('[data-testid=\"jobs-next-page\"]').click()");
  await cdp.waitFor(
    "document.querySelectorAll('[data-testid^=\"job-row-\"]').length === 5",
    "page 2 (5 rows)",
  );
  await cdp.waitFor(
    `Boolean(document.querySelector('[data-testid="retry-job-${cfg.legacyJobId}"]'))`,
    "legacy failed job retry button on page 2",
  );
  await cdp.waitFor(
    `document.querySelector('[data-testid="job-row-${cfg.page2SseJobId}"]')?.innerText.toUpperCase().includes('RUNNING')`,
    "page-2 SSE target job initially RUNNING",
  );

  // Back to page 1
  await cdp.eval("document.querySelector('[data-testid=\"jobs-prev-page\"]').click()");
  await cdp.waitFor(
    "document.querySelectorAll('[data-testid^=\"job-row-\"]').length === 20",
    "return to page 1 (20 rows)",
  );

  // Cancel queued job via UI (server already holds a blocking running job so this stays queued)
  const queuedInfo = await cdp.eval(`(async () => {
    const res = await fetch('/api/projects/${cfg.projectId}/jobs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ job_type: 'concept', prompt: 'cancel me', style: 'cel_shading', seed: 90 })
    });
    if (!res.ok) throw new Error('Create queued job failed: ' + res.status);
    return await res.json();
  })()`);
  const queuedId = queuedInfo.job_id;
  await cdp.waitFor(
    `Boolean(document.querySelector('[data-testid="cancel-job-${queuedId}"]'))`,
    `cancel button for ${queuedId}`,
  );
  await cdp.eval(`document.querySelector('[data-testid="cancel-job-${queuedId}"]').click()`);
  await cdp.waitFor(
    `document.querySelector('[data-testid="job-row-${queuedId}"]')?.innerText.toUpperCase().includes('CANCELLED')`,
    `cancelled status for ${queuedId}`,
  );

  // Release blocking worker job so subsequent retries can execute and succeed
  await fetch(`${cfg.url}/__e2e/release-worker`, { method: "POST" });

  // Retry the cancelled job from UI + concurrent duplicate POSTs to prove zero duplicate enqueue
  const dupCancelResp = await cdp.eval(`(async () => {
    const btn = document.querySelector('[data-testid="retry-job-${queuedId}"]');
    if (!btn) throw new Error('Missing retry button for cancelled job');
    btn.click();
    const postRetry = async () => {
      const r = await fetch('/api/jobs/${queuedId}/retry', { method: 'POST' });
      const text = await r.text();
      if (!r.ok) throw new Error('Cancelled retry HTTP ' + r.status + ': ' + text);
      return JSON.parse(text);
    };
    const [r1, r2] = await Promise.all([postRetry(), postRetry()]);
    return { id1: r1.job_id, id2: r2.job_id };
  })()`);
  if (!dupCancelResp.id1 || dupCancelResp.id1 !== dupCancelResp.id2) {
    throw new Error(`Duplicate cancel retry IDs mismatch: ${JSON.stringify(dupCancelResp)}`);
  }
  await cdp.waitFor(
    `document.querySelector('[data-testid="job-row-${dupCancelResp.id1}"]')?.innerText.toUpperCase().includes('SUCCEEDED')`,
    `cancelled retry succeeded (${dupCancelResp.id1})`,
  );

  // Navigate to page 2 where legacy failed inpaint job now lives and retry it with concurrent duplicate POST
  await cdp.eval("document.querySelector('[data-testid=\"jobs-next-page\"]').click()");
  await cdp.waitFor(
    `Boolean(document.querySelector('[data-testid="retry-job-${cfg.legacyJobId}"]'))`,
    "legacy retry button visible",
  );
  const dupLegacyResp = await cdp.eval(`(async () => {
    const btn = document.querySelector('[data-testid="retry-job-${cfg.legacyJobId}"]');
    if (!btn) throw new Error('Missing retry button for legacy job');
    btn.click();
    const r = await fetch('/api/jobs/${cfg.legacyJobId}/retry', { method: 'POST' });
    const text = await r.text();
    if (!r.ok) throw new Error('Legacy retry HTTP ' + r.status + ': ' + text);
    return JSON.parse(text);
  })()`);
  const legacyRetryId = dupLegacyResp.job_id;
  await cdp.waitFor(
    `document.querySelector('[data-testid="job-row-${cfg.legacyJobId}"]')?.innerText.includes('${legacyRetryId}')`,
    "legacy job displays retried_to_job_id badge",
  );

  // Return to page 1 so the newest legacy retry row completes visibly
  await cdp.eval("document.querySelector('[data-testid=\"jobs-prev-page\"]').click()");
  await cdp.waitFor(
    `document.querySelector('[data-testid="job-row-${legacyRetryId}"]')?.innerText.toUpperCase().includes('SUCCEEDED')`,
    `legacy retry succeeded (${legacyRetryId})`,
  );

  // Page-2 job changing during SSE outage -> reconnect WITHOUT reload -> verify FAILED & retry once
  await cdp.eval("document.querySelector('[data-testid=\"jobs-next-page\"]').click()");
  await cdp.waitFor(
    `Boolean(document.querySelector('[data-testid="job-row-${cfg.page2SseJobId}"]'))`,
    `page-2 SSE target ${cfg.page2SseJobId} visible on page 2`,
  );
  const preRange = await cdp.eval("document.querySelector('[data-testid=\"jobs-page-range\"]')?.innerText || ''");
  if (!preRange.startsWith("Hiển thị 21–")) {
    throw new Error(`Expected to be on page 2 before SSE outage, got: ${preRange}`);
  }
  const hasRetryBefore = await cdp.eval(`Boolean(document.querySelector('[data-testid="retry-job-${cfg.page2SseJobId}"]'))`);
  if (hasRetryBefore) {
    throw new Error("Expected no retry button on RUNNING page-2 job before outage");
  }
  const noReloadToken = await cdp.eval("window.__e2eNoReloadToken = 'no-reload-' + Date.now(); window.__e2eNoReloadToken;");

  await fetch(`${cfg.url}/__e2e/sse-drop`, { method: "POST" });
  await cdp.waitFor("document.body.innerText.includes('SSE: Ngắt')", "SSE disconnected badge");
  await fetch(`${cfg.url}/__e2e/fail-page2-job`, { method: "POST" });
  await fetch(`${cfg.url}/__e2e/sse-resume`, { method: "POST" });
  await cdp.waitFor("document.body.innerText.includes('SSE: Đang kết nối')", "SSE reconnected badge", 15000);

  const tokenAfter = await cdp.eval("window.__e2eNoReloadToken");
  if (tokenAfter !== noReloadToken) {
    throw new Error(`Page reloaded during SSE reconnect (expected ${noReloadToken}, got ${tokenAfter})`);
  }
  const postRange = await cdp.eval("document.querySelector('[data-testid=\"jobs-page-range\"]')?.innerText || ''");
  if (!postRange.startsWith("Hiển thị 21–")) {
    throw new Error(`Expected UI to stay on page 2 after SSE reconnect, got: ${postRange}`);
  }
  await cdp.waitFor(
    `document.querySelector('[data-testid="job-row-${cfg.page2SseJobId}"]')?.innerText.toUpperCase().includes('FAILED')`,
    `page-2 job ${cfg.page2SseJobId} updated to FAILED after no-reload reconnect`,
    15000,
  );
  await cdp.waitFor(
    `Boolean(document.querySelector('[data-testid="retry-job-${cfg.page2SseJobId}"]'))`,
    `retry button appeared for failed page-2 job ${cfg.page2SseJobId}`,
  );

  // Retry the page-2 job from UI alongside concurrent duplicate POSTs
  const dupPage2Resp = await cdp.eval(`(async () => {
    const btn = document.querySelector('[data-testid="retry-job-${cfg.page2SseJobId}"]');
    if (!btn) throw new Error('Missing retry button for page-2 job');
    btn.click();
    const postRetry = async () => {
      const r = await fetch('/api/jobs/${cfg.page2SseJobId}/retry', { method: 'POST' });
      const text = await r.text();
      if (!r.ok) throw new Error('Page-2 retry HTTP ' + r.status + ': ' + text);
      return JSON.parse(text);
    };
    const [r1, r2] = await Promise.all([postRetry(), postRetry()]);
    return { id1: r1.job_id, id2: r2.job_id };
  })()`);
  if (!dupPage2Resp.id1 || dupPage2Resp.id1 !== dupPage2Resp.id2) {
    throw new Error(`Duplicate page-2 retry IDs mismatch: ${JSON.stringify(dupPage2Resp)}`);
  }
  const page2RetryId = dupPage2Resp.id1;
  await cdp.waitFor(
    `document.querySelector('[data-testid="job-row-${cfg.page2SseJobId}"]')?.innerText.includes('${page2RetryId}')`,
    "page-2 job displays retried_to_job_id badge",
  );
  await cdp.eval("document.querySelector('[data-testid=\"jobs-prev-page\"]').click()");
  await cdp.waitFor(
    `document.querySelector('[data-testid="job-row-${page2RetryId}"]')?.innerText.toUpperCase().includes('SUCCEEDED')`,
    `page-2 retry succeeded (${page2RetryId})`,
  );

  return {
    cancelledJobId: queuedId,
    cancelledRetryId: dupCancelResp.id1,
    legacyRetryId,
    page2RetryId,
    noReloadVerified: tokenAfter === noReloadToken,
    consoleErrors: cdp.consoleErrors,
  };
}

async function runCreateApproveExportFlow(cdp) {
  await cdp.send("Page.navigate", { url: cfg.url });
  await cdp.waitFor("document.readyState === 'complete'", "document ready");
  await cdp.waitFor("document.body.innerText.includes('AssetLoom')", "app loaded");

  // Confirm neutral default style is cel_shading and submit ProjectCreateForm
  const defaults = await cdp.eval(`(() => {
    const form = document.querySelector('form');
    if (!form) throw new Error('ProjectCreateForm not found');
    const byLabel = (txt, sel) => {
      const lbl = Array.from(form.querySelectorAll('label')).find(l => l.innerText.includes(txt));
      return lbl && lbl.parentElement ? lbl.parentElement.querySelector(sel) : null;
    };
    const idInput = byLabel('Mã dự án', 'input');
    const nameInput = byLabel('Tên dự án', 'input');
    const styleSel = byLabel('Phong cách', 'select');
    const engineSel = byLabel('Engine', 'select');
    if (!idInput || !nameInput) throw new Error('Project inputs not found');
    return {
      defaultId: idInput.value,
      defaultName: nameInput.value,
      defaultStyle: styleSel ? styleSel.value : null,
      defaultEngine: engineSel ? engineSel.value : null,
    };
  })()`);
  if (defaults.defaultStyle !== "cel_shading") {
    throw new Error(`Expected neutral default style cel_shading, got ${defaults.defaultStyle}`);
  }

  await cdp.eval(`(() => {
    const form = document.querySelector('form');
    const byLabel = (txt, sel) => {
      const lbl = Array.from(form.querySelectorAll('label')).find(l => l.innerText.includes(txt));
      return lbl && lbl.parentElement ? lbl.parentElement.querySelector(sel) : null;
    };
    const setVal = (el, val) => {
      const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
      setter.call(el, val);
      el.dispatchEvent(new Event('input', { bubbles: true }));
      el.dispatchEvent(new Event('change', { bubbles: true }));
    };
    setVal(byLabel('Mã dự án', 'input'), ${JSON.stringify(cfg.projectId)});
    setVal(byLabel('Tên dự án', 'input'), ${JSON.stringify(cfg.projectName)});
    form.querySelector('button[type="submit"]').click();
  })()`);
  await cdp.waitFor(
    `document.body.innerText.includes('Đã tạo dự án ${cfg.projectId}.')`,
    "project created notice",
  );

  // Import synthetic RGBA PNG via real <input type="file">
  const doc = await cdp.send("DOM.getDocument");
  const fileNode = await cdp.send("DOM.querySelector", {
    nodeId: doc.root.nodeId,
    selector: 'input[type="file"][accept="image/png"]',
  });
  if (!fileNode.nodeId) throw new Error("File input not found");
  await cdp.send("DOM.setFileInputFiles", {
    nodeId: fileNode.nodeId,
    files: [cfg.pngPath],
  });
  await cdp.waitFor(
    "document.body.innerText.includes('Khóa Master')",
    "draft asset imported with Khóa Master button",
  );

  // Approve draft -> character_master rev 1
  await cdp.eval(`(() => {
    const btn = Array.from(document.querySelectorAll('button')).find(b => b.innerText.trim() === 'Khóa Master');
    if (!btn) throw new Error('Khóa Master button not found');
    btn.click();
  })()`);
  await cdp.waitFor(
    "document.body.innerText.includes('Xuất PNG+JSON')",
    "approved asset with Xuất PNG+JSON button",
  );

  // Export approved master PNG + manifest
  await cdp.eval(`(() => {
    const btn = Array.from(document.querySelectorAll('button')).find(b => b.innerText.trim() === 'Xuất PNG+JSON');
    if (!btn) throw new Error('Xuất PNG+JSON button not found');
    btn.click();
  })()`);
  await cdp.waitFor(
    "document.body.innerText.includes('Đã xuất exp_')",
    "export completed notice",
  );

  // Pack Animation Atlas via the actual browser UI (exported atlas PNG + manifest will be imported in Godot)
  await cdp.eval(`(() => {
    const btn = Array.from(document.querySelectorAll('button')).find(b => b.innerText.includes('Đóng gói Animation Atlas'));
    if (!btn) throw new Error('Đóng gói Animation Atlas button not found');
    btn.click();
  })()`);
  await cdp.waitFor(
    "document.body.innerText.includes('Đã đóng gói Animation Atlas atlas_')",
    "atlas export completed notice",
  );

  const exportInfo = await cdp.eval(`(async () => {
    const exps = await fetch('/api/projects/${cfg.projectId}/exports').then(r => r.json());
    const assets = await fetch('/api/projects/${cfg.projectId}/assets').then(r => r.json());
    const pkgs = await fetch('/api/projects/${cfg.projectId}/packages?package_type=atlas').then(r => r.json());
    return { exports: exps.exports, assets: assets.assets, atlasPackages: pkgs.packages };
  })()`);
  return {
    defaults,
    projectId: cfg.projectId,
    approvedAssets: exportInfo.assets.filter((a) => a.status === "approved"),
    exports: exportInfo.exports,
    atlasPackages: exportInfo.atlasPackages,
    consoleErrors: cdp.consoleErrors,
  };
}

const candidates = Array.isArray(cfg.browserCandidates) && cfg.browserCandidates.length > 0
  ? cfg.browserCandidates
  : [cfg.browserPath].filter(Boolean);
let browser = null;
let cdp = null;
try {
  browser = await startBrowser(candidates);
  cdp = new CdpClient(browser.wsUrl);
  await cdp.send("Page.enable");
  await cdp.send("Runtime.enable");
  await cdp.send("DOM.enable");
  await cdp.send("Network.enable");

  let result;
  if (scenario === "jobs_flow") {
    result = await runJobsFlow(cdp);
  } else if (scenario === "create_approve_export_flow") {
    result = await runCreateApproveExportFlow(cdp);
  } else {
    throw new Error(`Unknown scenario: ${scenario}`);
  }
  result.browserBinary = browser.selectedBinary;
  console.log("E2E_RESULT:" + JSON.stringify(result));
} finally {
  if (cdp) await cdp.close();
  if (browser?.proc) {
    try {
      browser.proc.kill();
    } catch {}
  }
  if (browser?.userDataDir) {
    try {
      fs.rmSync(browser.userDataDir, { recursive: true, force: true });
    } catch {}
  }
}
