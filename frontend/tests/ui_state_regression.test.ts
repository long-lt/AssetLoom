import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { test } from "node:test";
import {
  applyAdvisorStyle,
  applyProjectPreset,
  applyProjectStyle,
  buildCreateProjectPayload,
  createInitialStyleState,
  getProjectPreset,
  NEUTRAL_PROJECT_DEFAULTS,
  SU_VIET_SAMPLE_PRESET,
} from "../src/projectPresets.ts";
import {
  isCurrentRefresh,
  reconcileComparisonSelection,
  shouldApplyJobsResponse,
  shouldHandleProjectEvent,
} from "../src/uiState.ts";

test("stale or cross-project SSE refreshes cannot replace active project state", () => {
  assert.equal(isCurrentRefresh(2, 3, "project-a", "project-a"), false);
  assert.equal(isCurrentRefresh(3, 3, "project-a", "project-b"), false);
  assert.equal(isCurrentRefresh(3, 3, "project-a", "project-a"), true);
});

test("asset refresh preserves a manually chosen comparison pair", () => {
  const assets = [
    { asset_id: "a", parent_version_id: null },
    { asset_id: "b", parent_version_id: "a" },
    { asset_id: "c", parent_version_id: "b" },
  ];
  assert.deepEqual(
    reconcileComparisonSelection(assets, "c", { leftId: "a", rightId: "b" }, "c"),
    { leftId: "a", rightId: "b" },
  );
});

test("changing the selected asset resets comparison to its parent", () => {
  const assets = [
    { asset_id: "a", parent_version_id: null },
    { asset_id: "b", parent_version_id: "a" },
    { asset_id: "c", parent_version_id: "b" },
  ];
  assert.deepEqual(
    reconcileComparisonSelection(assets, "c", { leftId: "a", rightId: "b" }, "b"),
    { leftId: "b", rightId: "c" },
  );
});

test("SSE project filter ignores cross-project events and accepts matching or global events", () => {
  assert.equal(shouldHandleProjectEvent("", { project_id: "p1" }), false);
  assert.equal(shouldHandleProjectEvent("p1", { project_id: "p2" }), false);
  assert.equal(shouldHandleProjectEvent("p1", { project_id: "p1" }), true);
  assert.equal(shouldHandleProjectEvent("p1", {}), true);
});

test("default new-project preset is neutral and Su Viet sample is explicit opt-in", () => {
  const neutral = getProjectPreset("neutral");
  const serialized = JSON.stringify(neutral).toLowerCase();
  for (const forbidden of ["svhk", "sử việt", "vn-029", "lý thường kiệt", "nam quốc sơn hà"]) {
    assert.equal(serialized.includes(forbidden), false, `unexpected sample token: ${forbidden}`);
  }
  assert.equal(neutral.projectId, NEUTRAL_PROJECT_DEFAULTS.projectId);
  assert.equal(neutral.style, "cel_shading");

  const sample = getProjectPreset("su_viet");
  assert.deepEqual(sample, SU_VIET_SAMPLE_PRESET);
  assert.equal(sample.projectId, "svhk_pilot");
  assert.equal(sample.characterId, "VN-029");
});

test("buildCreateProjectPayload trims IDs/names and falls back to neutral style", () => {
  const payload = buildCreateProjectPayload({
    projectId: "  demo_01  ",
    projectName: "  Demo Game  ",
    style: "   ",
    engine: "Godot 4",
    cellSize: 256,
    fps: 12,
    rosterSize: 8,
    gpuBudget: 4,
    reviewBudget: 2,
  });
  assert.deepEqual(payload, {
    project_id: "demo_01",
    name: "Demo Game",
    style_guide_id: "cel_shading",
    style_keywords: "cel_shading",
    target_engine: "Godot 4",
    cell_size: 256,
    fps: 12,
    expected_roster_size: 8,
    gpu_hour_budget: 4,
    review_hour_budget: 2,
  });
});

test("changing hardware advisor style cannot alter saved project style for neutral or Su Viet presets", () => {
  // Neutral preset stays cel_shading regardless of advisor style changes
  let state = createInitialStyleState();
  state = applyAdvisorStyle(state, "pixel_art");
  state = applyAdvisorStyle(state, "painterly");
  const neutralPayload = buildCreateProjectPayload(state.createDraft);
  assert.equal(neutralPayload.style_guide_id, "cel_shading");
  assert.equal(neutralPayload.style_keywords, "cel_shading");
  assert.equal(state.advisorStyle, "painterly");

  // Loading Su Viet preset sets project style to painterly without mutating advisorStyle
  state = applyAdvisorStyle(state, "chibi");
  state = applyProjectPreset(state, "su_viet");
  assert.equal(state.advisorStyle, "chibi");
  // Changing advisor style again cannot alter Su Viet saved style
  state = applyAdvisorStyle(state, "cel_shading");
  const svPayload = buildCreateProjectPayload(state.createDraft);
  assert.equal(svPayload.project_id, "svhk_pilot");
  assert.equal(svPayload.style_guide_id, "painterly");
  assert.equal(svPayload.style_keywords, "painterly");
  assert.equal(state.advisorStyle, "cel_shading");

  // Changing project style updates saved style without altering advisorStyle
  state = applyProjectStyle(state, "pixel_art");
  assert.equal(buildCreateProjectPayload(state.createDraft).style_guide_id, "pixel_art");
  assert.equal(state.advisorStyle, "cel_shading");
});

test("App.tsx keeps newProjectStyle decoupled from hwStyle", () => {
  const appPath = path.resolve(import.meta.dirname, "../src/App.tsx");
  const src = fs.readFileSync(appPath, "utf8");
  const payloadMatch = src.match(/buildCreateProjectPayload\(\{[\s\S]*?\}\)/);
  assert.ok(payloadMatch, "buildCreateProjectPayload call not found in App.tsx");
  assert.equal(payloadMatch[0].includes("style: newProjectStyle"), true);
  assert.equal(payloadMatch[0].includes("style: hwStyle"), false);

  const presetMatch = src.match(/onLoadSuVietSample=\{\(\) => \{[\s\S]*?\}\}/);
  assert.ok(presetMatch, "onLoadSuVietSample handler not found in App.tsx");
  assert.equal(presetMatch[0].includes("setNewProjectStyle(preset.style)"), true);
  assert.equal(presetMatch[0].includes("setHwStyle("), false);
});

test("shouldApplyJobsResponse rejects stale page-2 responses after navigating to page 1", () => {
  // SSE/refresh started at offset=20 with reqId=4, then loadJobsPage(0) bumped reqId=5 & offset=0
  assert.equal(shouldApplyJobsResponse(4, 5, "project-a", "project-a", 20, 0), false);
  // Same reqId but offset changed
  assert.equal(shouldApplyJobsResponse(5, 5, "project-a", "project-a", 20, 0), false);
  // Different project
  assert.equal(shouldApplyJobsResponse(5, 5, "project-a", "project-b", 0, 0), false);
  // Current matching response is accepted
  assert.equal(shouldApplyJobsResponse(5, 5, "project-a", "project-a", 0, 0), true);
});

test("store.ts always uses bounded job pagination and App.tsx wires retry and paging", () => {
  const storePath = path.resolve(import.meta.dirname, "../src/store.ts");
  const storeSrc = fs.readFileSync(storePath, "utf8");
  assert.equal(storeSrc.includes("DEFAULT_JOBS_PAGE_SIZE = 20"), true);
  assert.equal(storeSrc.includes("loadJobsPage"), true);
  assert.equal(storeSrc.includes("_jobsReqId"), true);
  assert.equal(storeSrc.includes("shouldApplyJobsResponse"), true);
  const calls = storeSrc.match(/api\.listJobs\([^)]*\)/g) ?? [];
  assert.ok(calls.length >= 3, `expected >= 3 api.listJobs calls, got ${calls.length}`);
  for (const call of calls) {
    assert.equal(
      call.includes("limit") && call.includes("offset"),
      true,
      `unbounded api.listJobs call found: ${call}`,
    );
  }

  const appPath = path.resolve(import.meta.dirname, "../src/App.tsx");
  const appSrc = fs.readFileSync(appPath, "utf8");
  assert.equal(appSrc.includes("handleRetryJob"), true);
  assert.equal(appSrc.includes("api.retryJob"), true);
  assert.equal(appSrc.includes("loadJobsPage"), true);
  assert.equal(appSrc.includes('data-testid="jobs-next-page"'), true);
  assert.equal(appSrc.includes('data-testid="jobs-prev-page"'), true);
});
