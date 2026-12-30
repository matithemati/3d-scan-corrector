import type { ExportedModel, ExportSettings, MergedModel, Project } from "@scan/api-types";
import { useMemo, useState } from "react";
import { fromEngine, num, t } from "../../i18n";
import type { ModelFormat } from "../../shared";
import { currentModel, currentTexture, fileSize, numberFrom, outOfDate, sizeText } from "./geometry";
import { Progress } from "./Progress";
import { changesText } from "./refinement";
import { cancel, exportModel, useStore } from "./store";
import { Viewer } from "./Viewer";

const SIZES = [300, 200, 150, 100]; // mm
const LIGHTER = [2_000_000, 1_000_000, 500_000, 300_000, 200_000, 100_000];
const MOST_COLOURED = 500_000; // the engine's limit
const PIXELS = [2048, 4096, 8192] as const;
/** Usual bytes per triangle without and with an image, and of the image itself. */
const BYTES = { stl: [50, 50], glb: [24, 31], obj: [37, 67] } as const;
const IMAGE = { 2048: 1.2e6, 4096: 3.3e6, 8192: 10e6 } as const;
const FORMATS = { stl: "STL, for 3D printing", obj: "OBJ, for most 3D programs", glb: "GLB, everything in one file" } as const;

export function ExportStage({ project, merged }: { project: Project; merged: MergedModel }) {
  const last = project.exported;
  const current = currentModel(project)!;
  const changes = changesText(project);
  const { size: whole, triangles: most } = project.rebuilt ?? merged;
  const life = whole[1];
  const [size, setSize] = useState<string>(() => {
    const h = last?.settings.height_mm;
    return h ? (SIZES.includes(h) ? String(h) : "other") : "life";
  });
  const [other, setOther] = useState(() => (last?.settings.height_mm ? num(last.settings.height_mm / 10, 1, 0) : "25"));
  const texture = currentTexture(project);
  const [format, setFormat] = useState<ModelFormat>(last?.settings.format ?? "stl");
  const [wanted, setWanted] = useState(last?.settings.textured ?? true);
  const [pixels, setPixels] = useState<(typeof PIXELS)[number]>(last?.settings.texture_px ?? 4096);
  const [triangles, setTriangles] = useState<number | null>(last?.settings.triangles ?? null);
  const [detail, setDetail] = useState(last?.settings.face_detail ?? 0);
  const [encoding, setEncoding] = useState<ExportSettings["encoding"]>(last?.settings.encoding ?? "binary");
  const [unit, setUnit] = useState<ExportSettings["unit"]>(last?.settings.unit ?? "mm");
  const [up, setUp] = useState<ExportSettings["up"]>(last?.settings.up ?? "z");
  const [wall, setWall] = useState("1");
  const look = useStore((s) => s.look);
  const job = useStore((s) => s.jobs.export);
  const busy = job?.state === "running" || job?.state === "queued";

  const mini = size !== "life";
  const typed = numberFrom(other);
  const height = size === "life" ? life : size === "other" ? (typed ?? 0) * 10 : Number(size);
  const valid = height >= 10 && height <= 5000;
  const scale = valid ? height / life : 1;
  const limit = numberFrom(wall) ?? 1;
  const textured = wanted && texture !== null && format !== "stl";
  const all = !textured || most <= MOST_COLOURED;
  // The user's choice stays, and comes back when the colours are switched off.
  const asked = all || (triangles && triangles <= MOST_COLOURED) ? triangles : 300_000;
  const written = Math.min(asked ?? most, most);
  const perTriangle = format === "stl" && encoding === "ascii" ? 211 : BYTES[format][textured ? 1 : 0];
  const seam = useMemo(() => ({ line: merged.seam, centre: merged.head }), [merged]);

  function save() {
    const settings: ExportSettings = {
      height_mm: mini ? height : null,
      triangles: asked,
      face_detail: mini ? detail : 0,
      encoding,
      unit,
      up,
      format,
      textured,
      texture_px: pixels,
    };
    void exportModel(`${project.name} ${sizeText(height)}`, settings);
  }
  return (
    <>
      <main>
        <Viewer
          {...current}
          label={t("3D view of the model to export")}
          name={t("Full model")}
          seam={seam}
          thin={{ scale, limit }}
          other={
            last?.merged_revision === current.revision
              ? { model: "export", revision: last.revision, name: t("Last export"), side: "right" }
              : undefined
          }
        />
      </main>
      <aside aria-label={t("Export")}>
        <section aria-label={t("Size")}>
          <h2>{t("Size")}</h2>
          <label>
            {t("Height of the person")}
            <select
              value={size}
              disabled={busy}
              onChange={(e) => {
                // A small model can't show millions of triangles, and slicers are faster without them.
                if (size === "life" && triangles === null) setTriangles(1_000_000);
                if (e.target.value === "life") setTriangles(null);
                setSize(e.target.value);
              }}
            >
              <option value="life">{t("Life size, {size}", { size: sizeText(life) })}</option>
              {SIZES.map((s) => (
                <option key={s} value={s}>
                  {sizeText(s)}
                </option>
              ))}
              <option value="other">{t("Other height")}</option>
            </select>
          </label>
          {size === "other" && (
            <label>
              {t("Height in centimetres")}
              <input inputMode="decimal" value={other} disabled={busy} onChange={(e) => setOther(e.target.value)} />
            </label>
          )}
          {!valid && <p className="error">{t("Enter a height between 1 and 500 cm.")}</p>}
          {mini && valid && <p className="hint">{t("Scale 1 : {n}", { n: num(1 / scale, 1) })}</p>}
        </section>
        <section aria-label={t("Detail")}>
          <h2>{t("Detail")}</h2>
          <label>
            {t("Triangles")}
            <select
              value={asked ?? "all"}
              disabled={busy}
              onChange={(e) => setTriangles(e.target.value === "all" ? null : Number(e.target.value))}
            >
              {all && <option value="all">{t("All {n}", { n: num(most) })}</option>}
              {LIGHTER.filter((n) => (n < most || n === asked) && (all || n <= MOST_COLOURED)).map((n) => (
                <option key={n} value={n}>
                  {num(n)}
                </option>
              ))}
            </select>
          </label>
          {!all && (
            <p className="hint">
              {t("Up to {n} triangles with colours. The fine detail is in the image.", { n: num(MOST_COLOURED) })}
            </p>
          )}
          <p className="hint">
            {t("About {size}", { size: fileSize(written * perTriangle + (textured ? IMAGE[pixels] : 0) + 84) })}
          </p>
          {mini && (
            <label>
              {t("Emphasise facial features")}
              <input
                type="range"
                min={0}
                max={1}
                step={0.1}
                value={detail}
                disabled={busy}
                aria-valuetext={`${num(100 * detail)}%`}
                onChange={(e) => setDetail(Number(e.target.value))}
              />
            </label>
          )}
          {mini && (
            <p className="hint">
              {detail === 0
                ? t("Off. Small prints lose the finest lines of a face; this deepens them.")
                : t("{n}%. Export, then compare to see the effect.", { n: num(100 * detail) })}
            </p>
          )}
        </section>
        <section aria-label={t("Thin parts")}>
          <h2>{t("Thin parts")}</h2>
          <label>
            {t("Thinnest wall your printer can make, in mm")}
            <input inputMode="decimal" value={wall} onChange={(e) => setWall(e.target.value)} />
          </label>
          <label className="check">
            <input
              type="checkbox"
              checked={look === "thin"}
              onChange={(e) => useStore.setState({ look: e.target.checked ? "thin" : "clay" })}
            />
            {t("Show parts that would be too thin")}
          </label>
        </section>
        <section aria-label={t("File")}>
          <h2>{t("File")}</h2>
          <label>
            {t("Format")}
            <select value={format} disabled={busy} onChange={(e) => setFormat(e.target.value as ModelFormat)}>
              {(Object.keys(FORMATS) as ModelFormat[]).map((f) => (
                <option key={f} value={f}>
                  {t(FORMATS[f])}
                </option>
              ))}
            </select>
          </label>
          {format !== "stl" && (
            <label className="check">
              <input
                type="checkbox"
                checked={textured}
                disabled={busy || !texture}
                onChange={(e) => setWanted(e.target.checked)}
              />
              {t("With the colours of the photos")}
            </label>
          )}
          {format !== "stl" && !texture && <p className="hint">{t("Create the colours first to export them.")}</p>}
          {textured && (
            <label>
              {t("Image with the colours")}
              <select
                value={pixels}
                disabled={busy}
                onChange={(e) => setPixels(Number(e.target.value) as typeof pixels)}
              >
                {PIXELS.map((n) => (
                  <option key={n} value={n}>
                    {t("{n} × {n} pixels", { n })}
                  </option>
                ))}
              </select>
            </label>
          )}
          {format === "glb" ? (
            <p className="hint">{t("GLB files are always in metres, with Y up.")}</p>
          ) : (
          <details>
            <summary>
              {t(
                format === "obj"
                  ? "OBJ in {unit}, {axis} up"
                  : encoding === "binary"
                    ? "Binary STL in {unit}, {axis} up"
                    : "Text STL in {unit}, {axis} up",
                { unit, axis: up.toUpperCase() },
              )}
            </summary>
            {format === "stl" && <label>{t("Kind of STL")}<select value={encoding} disabled={busy} onChange={(e) => setEncoding(e.target.value as typeof encoding)}>
                <option value="binary">{t("Binary, small and fast")}</option>
                <option value="ascii">{t("Text (ASCII), 4 times larger")}</option>
              </select>
            </label>}
            <label>
              {t("Unit")}
              <select value={unit} disabled={busy} onChange={(e) => setUnit(e.target.value as typeof unit)}>
                <option value="mm">{t("Millimetres, what slicers expect")}</option>
                <option value="cm">{t("Centimetres")}</option>
                <option value="m">{t("Metres")}</option>
                <option value="in">{t("Inches")}</option>
              </select>
            </label>
            <label>
              {t("Upright axis")}
              <select value={up} disabled={busy} onChange={(e) => setUp(e.target.value as typeof up)}>
                <option value="z">{t("Z, stands upright in slicers")}</option>
                <option value="y">{t("Y, as in most 3D programs")}</option>
              </select>
            </label>
          </details>
          )}
          {changes && <p className="hint">{t("Includes {changes}.", { changes })}</p>}
          {outOfDate(merged, project) && (
            <p className="warning">
              {t("The scans have changed since they were merged. This exports the older result.")}
            </p>
          )}
          {busy ? (
            <Progress job={job} label={t("Export")} onCancel={() => cancel("export")} />
          ) : (
            <div className="row">
              <button disabled={!valid} onClick={save}>
                {t("Save {format}", { format: format.toUpperCase() })}
              </button>
              <button className="quiet" onClick={() => useStore.setState({ task: null })}>{t("Close")}</button>
            </div>
          )}
          {job?.state === "failed" && <p className="error">{fromEngine(job.error ?? "")}</p>}
        </section>
        {last && !busy && <LastExport last={last} />}
      </aside>
    </>
  );
}

function LastExport({ last }: { last: ExportedModel }) {
  const moved = last.deviation_mm;
  const others = last.others.map((o) => o.split(/[\\/]/).pop());
  return (
    <section aria-label={t("Last export")}>
      <h2>{t("Last export")}</h2>
      <p className="hint">{last.path.split(/[\\/]/).pop()}</p>
      {others.length > 0 && (
        <p className="hint">
          {t("Belongs to it: {files}. Keep these files together.", { files: others.join(", ") })}
        </p>
      )}
      <p className="hint">{t("Checked: one closed surface.")}</p>
      <dl>
        <dt>{t("Height")}</dt>
        <dd>{sizeText(last.size_mm[1])}</dd>
        <dt>{t("Triangles")}</dt>
        <dd>{num(last.triangles)}</dd>
        <dt>{t("File size")}</dt>
        <dd>{fileSize(last.file_bytes)}</dd>
        <dt>{t("Surface moved")}</dt>
        <dd>{moved === 0 ? t("Not at all") : moved < 0.01 ? t("Less than {n} mm", { n: num(0.01, 2) }) : t("Up to {n} mm", { n: num(moved, 2) })}</dd>
      </dl>
      <button className="quiet" onClick={() => void window.scan.showFile(last.path)}>{t("Show file")}</button>
    </section>
  );
}
