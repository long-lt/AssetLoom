import assert from "node:assert/strict";
import { test } from "node:test";
import {
  buildCreateProjectPayload,
  getProjectPreset,
  NEUTRAL_PROJECT_DEFAULTS,
  SU_VIET_SAMPLE_PRESET,
} from "../src/projectPresets.ts";
import {
  isCurrentRefresh,
  reconcileComparisonSelection,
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
