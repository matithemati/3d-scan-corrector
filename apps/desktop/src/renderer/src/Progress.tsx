import type { JobStatus } from "@scan/api-types";
import { fromEngine, t } from "../../i18n";

export function Progress({ job, label, onCancel }: { job: JobStatus; label: string; onCancel: () => void }) {
  return (
    <div className="working">
      <progress value={job.progress} aria-label={t("{name}: progress", { name: label })} />
      <span>{fromEngine(job.message)}</span>
      <button className="quiet" onClick={onCancel}>{t("Cancel")}</button>
    </div>
  );
}
