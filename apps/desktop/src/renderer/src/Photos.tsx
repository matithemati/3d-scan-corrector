import type { Photo, PhotoTags } from "@scan/api-types";
import { fromEngine, t, type Text } from "../../i18n";
import type { PhotoImage } from "./engine";
import { currentModel } from "./geometry";
import { type Status, status } from "./overlay";
import { photosOf } from "./parts";
import { Progress } from "./Progress";
import { cancel, importPhotos, matchPhotos, update, useStore } from "./store";
import { useLoaded } from "./Viewer";

export const ANGLES: Record<PhotoTags["angle"], Text> = {
  front: "Front",
  left_three_quarter: "Left 3/4",
  right_three_quarter: "Right 3/4",
  left_profile: "Left profile",
  right_profile: "Right profile",
  back: "Back",
};
const FRAMINGS: Record<PhotoTags["framing"], Text> = {
  close_up: "Close-up",
  upper_body: "Upper body",
  full_body: "Full body",
};
/** Below this the photo shows less facial detail than a typical scan holds. */
const SHARP_FACE_PX = 350;
const STATUS: Record<Status, Text> = {
  none: "Not matched",
  old: "Match is out of date",
  unsure: "Match needs a look",
  good: "Matched",
};

export function useMatching() {
  const job = useStore((s) => s.jobs.match);
  return job?.state === "running" || job?.state === "queued";
}

function useCurrent() {
  const project = useStore((s) => s.project);
  return project && currentModel(project);
}

/** `version` changes when the picture does. Null as id loads nothing. */
export function usePicture(id: string | null, size: PhotoImage, version = "") {
  const client = useStore((s) => s.client)!;
  const { value, error } = useLoaded(
    id && `${id} ${size} ${version}`,
    async (signal) => URL.createObjectURL(await client.photo(id!, size, signal)),
    (url) => URL.revokeObjectURL(url),
  );
  return { url: id && value, error };
}

export function Photos() {
  const project = useStore((s) => s.project);
  const photos = project ? photosOf(project, "person") : [];
  const job = useStore((s) => s.jobs.photos);
  const current = useCurrent();
  const match = useStore((s) => s.jobs.match);
  const matching = useMatching();
  const adding = job?.state === "running" || job?.state === "queued";
  const busy = adding || matching;
  const open = current && photos.some((p) => ["none", "old"].includes(status(p, current.revision)));
  const small = photos.length > 0 && photos.every((p) => p.face_px < SHARP_FACE_PX);
  return (
    <section aria-label={t("Photos")}>
      <h2>{t("Photos")}</h2>
      {photos.length === 0 && (
        <p className="hint">
          {t("Front, both sides and both 3/4 views work best. Sharp close-ups of the head help most.")}
        </p>
      )}
      {photos.map((p) => (
        <PhotoRow key={p.id} photo={p} />
      ))}
      {small && (
        <p className="warning">
          {t("The face is small in every photo, so they can guide proportions but not fine detail. Add a close-up if you have one.")}
        </p>
      )}
      {adding && <Progress job={job} label={t("Photos")} onCancel={() => cancel("photos")} />}
      {matching && <Progress job={match!} label={t("Matching")} onCancel={() => cancel("match")} />}
      {[job, match].map((j) => j?.state === "failed" && <p key={j.id} className="error">{fromEngine(j.error ?? "")}</p>)}
      {[job, match].flatMap((j) => (j?.state === "succeeded" ? j.notes : [])).map((n) => (
        <p key={n} className="warning">
          {fromEngine(n)}
        </p>
      ))}
      {!busy && (
        <div className="row">
          <button className={photos.length ? "quiet" : ""} onClick={() => void importPhotos()}>
            {t("Add photos")}
          </button>
          {open && <button onClick={() => void matchPhotos()}>{t("Match photos")}</button>}
        </div>
      )}
    </section>
  );
}

function PhotoRow({ photo }: { photo: Photo }) {
  const { url } = usePicture(photo.id, "thumb");
  const current = useCurrent();
  const shown = useStore((s) => s.task === "photo" && s.photo === photo.id);
  const state = status(photo, current?.revision ?? null);
  const picture = url ? <img src={url} alt="" /> : <div className="blank" />;
  const tag = (part: Partial<PhotoTags>) => update((c) => c.tagPhoto(photo.id, { ...photo.tags, ...part }));
  return (
    <div className="photo" role="group" aria-label={photo.source_name}>
      {current ? (
        <button
          className="open"
          aria-label={t("Compare {name} with the model", { name: photo.source_name })}
          aria-pressed={shown}
          onClick={() => useStore.setState({ shown: "merged", task: "photo", photo: photo.id })}
        >
          {picture}
        </button>
      ) : (
        picture
      )}
      <div>
        {current && <small className={state === "old" || state === "unsure" ? "warning" : ""}>{t(STATUS[state])}</small>}
        <select
          aria-label={t("Angle")}
          value={photo.tags.angle}
          onChange={(e) => void tag({ angle: e.target.value as PhotoTags["angle"] })}
        >
          {Object.entries(ANGLES).map(([value, name]) => (
            <option key={value} value={value}>
              {t(name)}
            </option>
          ))}
        </select>
        <select
          aria-label={t("Framing")}
          value={photo.tags.framing}
          onChange={(e) => void tag({ framing: e.target.value as PhotoTags["framing"] })}
        >
          {Object.entries(FRAMINGS).map(([value, name]) => (
            <option key={value} value={value}>
              {t(name)}
            </option>
          ))}
        </select>
        {!photo.confirmed && (
          <button className="link warning" onClick={() => void tag({})}>{t("Not sure. Correct?")}</button>
        )}
        <button className="link" onClick={() => void update((c) => c.removePhoto(photo.id))}>{t("Remove")}</button>
      </div>
    </div>
  );
}
