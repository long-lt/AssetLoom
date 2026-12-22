// Zero-dependency CDP browser E2E runner for AssetLoom P1 tests (Node 22 built-in WebSocket + fetch).
// Usage: node browser_e2e_runner.mjs <scenario> <json-config>
import { spawn } from "node:child_process";
import fs from "node:fs";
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

async function startBrowser(browserPath, userDataDir) {
  const args = [
    "--headless=new",
    "--disable-gpu",
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-dev-shm-usage",
    "--remote-debugging-port=0",
    `--user-data-dir=${userDataDir}`,
    "about:blank",
  ];
  const proc = spawn(browserPath, args, { stdio: ["ignore", "pipe", "pipe"] });
  const wsEndpoint = await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error("Timed out waiting for DevTools endpoint")), 20000);
    let buf = "";
    const onData = (chunk) => {
      buf += chunk.toString("utf8");
      const m = buf.match(/DevTools listening on (ws:\/\/127\.0\.0\.1:\d+\/[^\s]+)/);
      if (m) {
        clearTimeout(timer);
        resolve(m[1]);
      }
    };
    proc.stderr.on("data", onData);
    proc.stdout.on("data", onData);
    proc.once("exit", (code) => {
      clearTimeout(timer);
      reject(new Error(`Browser exited early with code ${code}: ${buf}`));
    });
    proc.once("error", (err) => {
      clearTimeout(timer);
      reject(err);
    });
  });
  const baseUrl = wsEndpoint.replace(/^ws:/, "http:").replace(/\/devtools\/browser\/.*$/, "");
  let pageTarget = null;
  for (let i = 0; i < 40; i++) {
    const list = await fetch(`${baseUrl}/json/list`).then((r) => r.json());
    pageTarget = list.find((t) => t.type === "page" && t.webSocketDebuggerUrl);
    if (pageTarget) break;
    await sleep(100);
  }
  if (!pageTarget) {
    proc.kill();
    throw new Error("Could not find CDP page target");
  }
  return { proc, wsUrl: pageTarget.webSocketDebuggerUrl };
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

  // Page 2 shows remaining 5 jobs including the legacy failed inpaint job
  await cdp.eval("document.querySelector('[data-testid=\"jobs-next-page\"]').click()");
  await cdp.waitFor(
    "document.querySelectorAll('[data-testid^=\"job-row-\"]').length === 5",
    "page 2 (5 rows)",
  );
  await cdp.waitFor(
    `Boolean(document.querySelector('[data-testid="retry-job-${cfg.legacyJobId}"]'))`,
    "legacy failed job retry button on page 2",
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
    const [r1, r2] = await Promise.all([
      fetch('/api/jobs/${queuedId}/retry', { method: 'POST' }).then((r) => r.json()),
      fetch('/api/jobs/${queuedId}/retry', { method: 'POST' }).then((r) => r.json()),
    ]);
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
    const r = await fetch('/api/jobs/${cfg.legacyJobId}/retry', { method: 'POST' }).then((x) => x.json());
    return r;
  })()`);
  const legacyRetryId = dupLegacyResp.job_id;
  await cdp.waitFor(
    `document.querySelector('[data-testid="job-row-${cfg.legacyJobId}"]')?.innerText.includes('${legacyRetryId}')`,
    "legacy job displays retried_to_job_id badge",
  );

  // Return to page 1 so the newest retry row and missed SSE event will be visible
  await cdp.eval("document.querySelector('[data-testid=\"jobs-prev-page\"]').click()");
  await cdp.waitFor(
    `document.querySelector('[data-testid="job-row-${legacyRetryId}"]')?.innerText.toUpperCase().includes('SUCCEEDED')`,
    `legacy retry succeeded (${legacyRetryId})`,
  );

  // Test real EventSource disconnect + missed backend update + auto-reconnect refresh
  await fetch(`${cfg.url}/__e2e/sse-drop`, { method: "POST" });
  await cdp.waitFor("document.body.innerText.includes('SSE: Ngắt')", "SSE disconnected badge");
  const missedJob = await fetch(`${cfg.url}/__e2e/publish-missed-job`, { method: "POST" }).then((r) => r.json());
  await fetch(`${cfg.url}/__e2e/sse-resume`, { method: "POST" });
  await cdp.waitFor("document.body.innerText.includes('SSE: Đang kết nối')", "SSE reconnected badge", 15000);
  await cdp.waitFor(
    `Boolean(document.querySelector('[data-testid="job-row-${missedJob.job_id}"]'))`,
    `missed job ${missedJob.job_id} synced after SSE reconnect`,
    15000,
  );

  return {
    cancelledJobId: queuedId,
    cancelledRetryId: dupCancelResp.id1,
    legacyRetryId,
    missedJobId: missedJob.job_id,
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

  const exportInfo = await cdp.eval(`(async () => {
    const exps = await fetch('/api/projects/${cfg.projectId}/exports').then(r => r.json());
    const assets = await fetch('/api/projects/${cfg.projectId}/assets').then(r => r.json());
    return { exports: exps.exports, assets: assets.assets };
  })()`);
  return {
    defaults,
    projectId: cfg.projectId,
    approvedAssets: exportInfo.assets.filter((a) => a.status === "approved"),
    exports: exportInfo.exports,
    consoleErrors: cdp.consoleErrors,
  };
}

const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), "assetloom-cdp-"));
let browser = null;
let cdp = null;
try {
  browser = await startBrowser(cfg.browserPath, userDataDir);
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
  console.log("E2E_RESULT:" + JSON.stringify(result));
} finally {
  if (cdp) await cdp.close();
  if (browser?.proc) {
    try {
      browser.proc.kill();
    } catch {}
  }
  try {
    fs.rmSync(userDataDir, { recursive: true, force: true });
  } catch {}
}
