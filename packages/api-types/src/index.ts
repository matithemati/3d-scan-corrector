import type { components } from "./generated";

type Schemas = components["schemas"];
export type Health = Schemas["Health"];
export type JobStatus = Schemas["JobStatus"];
export type Project = Schemas["Project"];
export type Scan = Schemas["Scan"];
export type ScanSettings = Schemas["ScanSettings-Output"];
export type Diagnostics = Schemas["Diagnostics"];
export type MergedModel = Schemas["MergedModel"];
export type ExportedModel = Schemas["ExportedModel"];
export type ExportSettings = Schemas["ExportSettings-Output"];
export type Pin = Schemas["Pin"];
export type PinName = Pin["name"];
export type Photo = Schemas["Photo"];
export type Subject = Photo["of"];
export type PhotoTags = Schemas["PhotoTags-Output"];
export type PhotoCamera = Schemas["PhotoCamera"];
export type PhotoMatch = Schemas["PhotoMatch"];
export type PhotoPin = Schemas["PhotoPin"];
export type Difference = Schemas["Difference"];
export type Rebuilt = Schemas["Rebuilt"];
export type RebuildSettings = Rebuilt["settings"];
export type Refinement = Schemas["Refinement"];
export type RefinePass = Schemas["RefinePass"];
export type MarkedArea = Schemas["MarkedArea"];
export type Fix = Schemas["Fix"];
export type FixSetting = Schemas["FixSetting"];
export type Touch = Schemas["Touch-Output"];
export type Texture = Schemas["Texture"];
export type Estimate = Schemas["Estimate"];
export type KeyStatus = Schemas["KeyStatus"];
export type MeshyBalance = Schemas["MeshyBalance"];
export type ClaudeModel = Schemas["TestKeyRequest"]["model"];
export type Role = Scan["role"];
/** Everything that can be shown in the viewer. */
export type Model = Role | "merged" | "before" | "rebuilt" | "refined" | "export";
export type Axis = ScanSettings["up"];
export type Unit = ScanSettings["unit"];
export type JobRequest =
  | Schemas["ImportScanRequest"]
  | Schemas["PrepareScanRequest"]
  | Schemas["CheckScanRequest"]
  | Schemas["MergeRequest"]
  | Schemas["ExportRequest"]
  | Schemas["ImportPhotosRequest"]
  | Schemas["MatchPhotosRequest"]
  | Schemas["RefineRequest"]
  | Schemas["EvenRequest"]
  | Schemas["AdjustRequest"]
  | Schemas["RebuildRequest"]
  | Schemas["PaintRequest"];
