export interface ComparisonAssetRef {
  asset_id: string;
  parent_version_id: string | null;
}

export interface ComparisonSelection {
  leftId: string;
  rightId: string;
}

export function isCurrentRefresh(
  requestId: number,
  latestRequestId: number,
  requestProjectId: string,
  activeProjectId: string,
): boolean {
  return requestId === latestRequestId && requestProjectId === activeProjectId;
}

export function shouldApplyJobsResponse(
  requestId: number,
  latestRequestId: number,
  requestProjectId: string,
  activeProjectId: string,
  requestOffset: number,
  currentOffset: number,
): boolean {
  return (
    requestId === latestRequestId &&
    requestProjectId === activeProjectId &&
    requestOffset === currentOffset
  );
}

export function shouldHandleProjectEvent(
  activeProjectId: string,
  eventPayload: { project_id?: string | null } | null | undefined,
): boolean {
  if (!activeProjectId) return false;
  if (eventPayload?.project_id && eventPayload.project_id !== activeProjectId) {
    return false;
  }
  return true;
}

export function reconcileComparisonSelection(
  assets: ComparisonAssetRef[],
  selectedAssetId: string | null,
  current: ComparisonSelection,
  previousSelectedAssetId: string | null,
): ComparisonSelection {
  if (assets.length < 2) {
    return { leftId: assets[0]?.asset_id ?? "", rightId: "" };
  }

  const currentPairStillExists =
    assets.some((asset) => asset.asset_id === current.leftId) &&
    assets.some((asset) => asset.asset_id === current.rightId);
  if (currentPairStillExists && selectedAssetId === previousSelectedAssetId) {
    return current;
  }

  const right =
    assets.find((asset) => asset.asset_id === selectedAssetId) ?? assets[assets.length - 1];
  const parent = right.parent_version_id
    ? assets.find((asset) => asset.asset_id === right.parent_version_id)
    : assets.find((asset) => asset.asset_id !== right.asset_id);

  return {
    leftId: parent?.asset_id ?? assets[0].asset_id,
    rightId: right.asset_id,
  };
}
