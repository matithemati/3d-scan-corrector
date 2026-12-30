import type { Diagnostics, Scan, ScanSettings, Unit } from "@scan/api-types";
import { useState } from "react";
import { num, t, type Text, tn } from "../../i18n";
import { heightInMm, turn, type Turn } from "./geometry";
import { run, useStore } from "./store";

const UNITS: Record<Unit, Text> = { mm: "Millimetres", cm: "Centimetres", m: "Metres", in: "Inches" };
const TURNS: [Turn, Text][] = [
  ["left", "Turn left"],
  ["right", "Turn right"],
  ["forward", "Tip forward"],
  ["over", "Upside down"],
];

export const same = (a: ScanSettings, b: ScanSettings) =>
  (Object.keys(a) as (keyof ScanSettings)[]).every((k) => a[k] === b[k]);

export function ScanPanel(props: { scan: Scan; draft: ScanSettings; onDraft: (s: ScanSettings) => void }) {
  const { scan, draft, onDraft } = props;
  const job = useStore((s) => s.jobs[scan.role]);
  const busy = job?.state === "running" || job?.state === "queued";
  const change = (part: Partial<ScanSettings>) => onDraft({ ...draft, ...part });
  const changed = !same(draft, scan.settings);
  const unsure = scan.detected.orientation_from !== "face" && same(scan.settings, scan.detected.settings);
  const apply = (settings: ScanSettings) =>
    run(scan.role, { kind: "prepare_scan", role: scan.role, settings });

  return (
    <aside aria-label={t("Scan details")}>
      <section aria-label={t("Direction")}>
        <h2>{t("Direction")}</h2>
        <p className={unsure ? "warning" : "hint"}>
          {unsure
            ? t("No face was found, so this is a guess. Turn the scan until the person stands upright, facing you in the front view.")
            : t("In the front view the person should stand upright, facing you.")}
        </p>
        <div className="pair">
          {TURNS.map(([how, label]) => (
            <button key={how} className="quiet" disabled={busy} onClick={() => change(turn(draft, how))}>
              {t(label)}
            </button>
          ))}
        </div>
      </section>

      <section aria-label={t("Size")}>
        <h2>{t("Size")}</h2>
        <dl>
          <dt>{scan.role === "body" ? t("Height") : t("Scan height")}</dt>
          <dd>{num(scan.clean.size[1] / 10, 1)} cm</dd>
        </dl>
        {!scan.detected.unit_clear && (
          <p className="warning">{t("The file's unit is unclear. Check that this height is realistic.")}</p>
        )}
        <label>
          {t("File unit")}
          <select disabled={busy} value={draft.unit} onChange={(e) => change({ unit: e.target.value as Unit })}>
            {Object.entries(UNITS).map(([unit, name]) => (
              <option key={unit} value={unit}>
                {t(name)}
              </option>
            ))}
          </select>
        </label>
        {scan.role === "body" && <HeightForm scan={scan} disabled={busy || changed} />}
      </section>

      <section aria-label={t("Cleaning")}>
        <h2>{t("Cleaning")}</h2>
        {scan.clean.floor_found && (
          <label className="check">
            <input
              type="checkbox"
              disabled={busy}
              checked={draft.remove_floor}
              onChange={(e) => change({ remove_floor: e.target.checked })}
            />
            {t("Remove the floor under the feet")}
          </label>
        )}
        <label className="check">
          <input
            type="checkbox"
            disabled={busy}
            checked={draft.remove_islands}
            onChange={(e) => change({ remove_islands: e.target.checked })}
          />
          {t("Remove floating pieces")}
        </label>
      </section>

      {changed && (
        <div className="apply">
          <button disabled={busy} onClick={() => void apply(draft)}>{t("Apply changes")}</button>
          <button className="quiet" disabled={busy} onClick={() => onDraft(scan.settings)}>{t("Discard")}</button>
        </div>
      )}
      {!changed && !same(scan.settings, scan.detected.settings) && (
        <button className="quiet" disabled={busy} onClick={() => onDraft(scan.detected.settings)}>
          {t("Go back to detected settings")}
        </button>
      )}

      <Findings scan={scan} />
    </aside>
  );
}

function HeightForm({ scan, disabled }: { scan: Scan; disabled: boolean }) {
  const [value, setValue] = useState("");
  const [unit, setUnit] = useState<"cm" | "in">("cm");
  const face = useStore((s) => s.project?.face);
  const mm = heightInMm(value, unit);

  async function rescale() {
    if (!mm) return;
    // The two scans share one scanner, so the same correction applies to both.
    const correction = (scan.settings.correction * mm) / scan.clean.size[1];
    const jobs = [scan, face].flatMap((s) =>
      s
        ? [run(s.role, { kind: "prepare_scan", role: s.role, settings: { ...s.settings, correction } })]
        : [],
    );
    if ((await Promise.all(jobs)).every(Boolean)) setValue("");
  }

  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        void rescale();
      }}
    >
      <label htmlFor="height">{t("Person's real height, if you know it")}</label>
      <div className="row">
        <input
          id="height"
          inputMode="decimal"
          value={value}
          placeholder={num(scan.clean.size[1] / (unit === "cm" ? 10 : 25.4), 1)}
          onChange={(e) => setValue(e.target.value)}
        />
        <select aria-label={t("Height unit")} value={unit} onChange={(e) => setUnit(e.target.value as "cm" | "in")}>
          <option value="cm">cm</option>
          <option value="in">{t("in|inches")}</option>
        </select>
        <button className="quiet" disabled={disabled || !mm}>{t("Rescale")}</button>
      </div>
      {face && <p className="hint">{t("The face scan is rescaled with it.")}</p>}
    </form>
  );
}

/** Problems worth knowing about, in plain words. */
export function problems(d: Diagnostics): string[] {
  const found = [
    ["openEdges", d.boundary_loops],
    ["pieces", d.small_components],
    ["flat", d.degenerate_faces],
    ["duplicates", d.duplicate_faces],
    ["sharedEdges", d.non_manifold_edges],
    ["touching", d.non_manifold_vertices ?? 0],
    ["opposite", d.inconsistent_edges],
    ["crossing", d.self_intersecting_faces ?? 0],
  ] as const;
  const list = found.filter(([, n]) => n > 0).map(([what, n]) => tn(what, n));
  return d.inside_out ? [t("The whole surface is inside out"), ...list] : list;
}

function Findings({ scan }: { scan: Scan }) {
  const check = useStore((s) => s.jobs[`${scan.role}-check`]);
  const { diagnostics: d, clean } = scan;
  const found = problems(d);
  const unchecked = d.self_intersecting_faces === null;
  const checking = unchecked && (check?.state === "running" || check?.state === "queued");
  return (
    <>
      <section aria-label={t("Original file")}>
        <h2>{t("Original file")}</h2>
        <dl>
          <dt>{t("Format")}</dt>
          <dd>{d.encoding === "binary" ? t("Binary STL") : t("ASCII STL")}</dd>
          <dt>{t("Triangles")}</dt>
          <dd>{num(d.triangles)}</dd>
          <dt>{t("Points")}</dt>
          <dd>
            {num(d.welded_vertices)} <small>{t("({n} before joining)", { n: num(d.raw_vertices) })}</small>
          </dd>
          <dt>{t("Size")}</dt>
          <dd>
            {d.size.map((s) => num(Number(s.toPrecision(5)), 3, 0)).join(" × ")} <small>{t("in file units")}</small>
          </dd>
        </dl>
        {found.length > 0 ? (
          <ul>
            {found.map((f) => (
              <li key={f}>{f}</li>
            ))}
          </ul>
        ) : (
          <p className="hint">{unchecked ? t("No damage found so far.") : t("No damage found.")}</p>
        )}
        {checking && <p className="hint">{t("Still checking for surfaces that cross each other…")}</p>}
        {unchecked && !checking && (
          <button
            className="quiet"
            onClick={() => void run(`${scan.role}-check`, { kind: "check_scan", role: scan.role })}
          >
            {t("Check for crossing surfaces")}
          </button>
        )}
      </section>
      <section aria-label={t("Cleaned scan")}>
        <h2>{t("Cleaned scan")}</h2>
        <dl>
          <dt>{t("Triangles")}</dt>
          <dd>{num(clean.triangles)}</dd>
          <dt>{t("Detail")}</dt>
          <dd>
            {num(clean.median_edge, 2)} mm <small>{t("between points")}</small>
          </dd>
          <dt>{t("Surface")}</dt>
          <dd>{clean.watertight ? t("Closed|surface") : clean.boundary_loops ? tn("holes", clean.boundary_loops) : t("Needs repair")}</dd>
          {clean.floor_removed && (
            <>
              <dt>{t("Floor")}</dt>
              <dd>{t("Removed|floor")}</dd>
            </>
          )}
          {clean.islands_removed > 0 && (
            <>
              <dt>{t("Floating pieces")}</dt>
              <dd>{t("{n} removed", { n: num(clean.islands_removed) })}</dd>
            </>
          )}
        </dl>
      </section>
    </>
  );
}
