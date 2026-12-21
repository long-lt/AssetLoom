import assert from "node:assert/strict";
import { test } from "node:test";
import { isCurrentRefresh, reconcileComparisonSelection } from "../src/uiState.ts";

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
