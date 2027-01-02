import type { Photo, PhotoTags, Project } from "@scan/api-types";
import { fromEngine, t, type Text } from "../../i18n";
import { type Part, photosOf } from "./parts";
import { usePicture } from "./Photos";
import { Progress } from "./Progress";
import { cancel, importPhotos, update, useStore } from "./store";

const TEXTS: Record<Part, { title: Text; hint: Text; add: Text; sides: Record<PhotoTags["side"], Text> }> = {
  shoes: {
    title: "Photos of the shoes",
    hint: "Optional. Best are the outer side, the inner side and the view from above, with the whole shoe on a plain floor of another colour.",
    add: "Add photos of the shoes",
    sides: { left: "Left shoe", right: "Right shoe", both: "Both shoes" },
  },
  hands: {
    title: "Photos of the hands",
    hint: "Optional. Best are the back of the hand and the palm, with the fingers apart, on a plain background. One hand is enough for both.",
    add: "Add photos of the hands",
    sides: { left: "Left hand", right: "Right hand", both: "Both hands" },
  },
};

/** Photos of nothing but hands or shoes. */
export function CloseUps(props: { of: Part; project: Project; disabled: boolean; onAdd: () => void; onSide: () => void }) {
  const { of, project, disabled, onAdd, onSide } = props;
  const job = useStore((s) => s.jobs[of]);
  const adding = job?.state === "running" || job?.state === "queued";
  const { title, hint, add, sides } = TEXTS[of];
  return (
    <div role="group" className="stack" aria-label={t(title)}>
      <h3>{t(title)}</h3>
      <p className="hint">{t(hint)}</p>
      {photosOf(project, of).map((p) => (
        <Row key={p.id} photo={p} sides={sides} disabled={disabled} onSide={onSide} />
      ))}
      {adding && <Progress job={job} label={t(title)} onCancel={() => cancel(of)} />}
      {job?.state === "failed" && <p className="error">{fromEngine(job.error ?? "")}</p>}
      {job?.state === "succeeded" && job.notes.map((n) => <p key={n} className="warning">{fromEngine(n)}</p>)}
      {!adding && (
        <div className="row">
          <button
            type="button"
            className="quiet"
            disabled={disabled}
            onClick={() => {
              onAdd();
              void importPhotos(of);
            }}
          >
            {t(add)}
          </button>
        </div>
      )}
    </div>
  );
}

function Row(props: { photo: Photo; sides: Record<PhotoTags["side"], Text>; disabled: boolean; onSide: () => void }) {
  const { photo, sides, disabled, onSide } = props;
  const { url } = usePicture(photo.id, "thumb");
  return (
    <div className="photo" role="group" aria-label={photo.source_name}>
      {url ? <img src={url} alt="" /> : <div className="blank" />}
      <div>
        <select
          aria-label={t("What it shows")}
          value={photo.tags.side}
          disabled={disabled}
          onChange={(e) => {
            onSide();
            void update((c) => c.tagPhoto(photo.id, { ...photo.tags, side: e.target.value as PhotoTags["side"] }));
          }}
        >
          {(Object.keys(sides) as PhotoTags["side"][]).map((side) => (
            <option key={side} value={side}>
              {t(sides[side])}
            </option>
          ))}
        </select>
        <button type="button" className="link" disabled={disabled} onClick={() => void update((c) => c.removePhoto(photo.id))}>
          {t("Remove")}
        </button>
      </div>
    </div>
  );
}
