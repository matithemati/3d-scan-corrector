import type { ClaudeModel } from "@scan/api-types";
import { type FormEvent, useEffect, useRef, useState } from "react";
import { fromEngine, type Language, num, t, type Text } from "../../i18n";
import { changeClaude, changeLanguage, useStore } from "./store";

export const MODELS: Record<ClaudeModel, { name: string; hint: Text }> = {
  "claude-sonnet-5-6": { name: "Claude Sonnet 5.6", hint: "Good and affordable. The usual choice." },
  "claude-opus-5-6": {
    name: "Claude Opus 5.6",
    hint: "More capable, about twice the price. Anthropic keeps what you send for 30 days.",
  },
};
const STORE: Text = navigator.userAgent.includes("Windows") ? "Windows Credential Manager" : "macOS Keychain";

type KeyProps = {
  heading: Text;
  about: Text;
  promise: Text;
  asking: Text;
  example: string;
  /** Shown once a new key is saved, and after a test, when `test` says nothing of its own. */
  works: { saved: Text; tested: Text };
  stored: boolean | null;
  onStored: (saved: boolean) => void;
  save: (key: string) => Promise<unknown>;
  remove: () => Promise<unknown>;
  test: () => Promise<string | void>;
};

/** A key goes to the engine, which hands it to the system's own store. It never comes back. */
function KeySection(p: KeyProps) {
  const store = t(STORE);
  const [key, setKey] = useState("");
  const [replacing, setReplacing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<{ ok: boolean; text: string } | null>(null);

  async function act(action: () => Promise<string>) {
    setBusy(true);
    setResult(null);
    try {
      setResult({ ok: true, text: await action() });
    } catch (e) {
      setResult({ ok: false, text: fromEngine((e as Error).message) });
    } finally {
      setBusy(false);
    }
  }
  function save(e: FormEvent) {
    e.preventDefault();
    const typed = key;
    setKey(""); // not needed here any longer
    void act(async () => {
      await p.save(typed);
      setReplacing(false);
      p.onStored(true);
      return (await p.test()) || t(p.works.saved);
    });
  }
  async function remove() {
    await p.remove();
    p.onStored(false);
    return t("The key was removed.");
  }

  return (
    <section aria-label={t(p.heading)}>
      <h2>{t(p.heading)}</h2>
      <p className="hint">{t(p.about)}</p>
      {p.stored && !replacing ? (
        <>
          <p>{t("A key is saved in the {store}.", { store })}</p>
          <div className="row">
            <button disabled={busy} onClick={() => void act(async () => (await p.test()) || t(p.works.tested))}>
              {t("Test connection")}
            </button>
            <button className="quiet" disabled={busy} onClick={() => setReplacing(true)}>{t("Replace")}</button>
            <button className="quiet" disabled={busy} onClick={() => void act(remove)}>
              {t("Remove")}
            </button>
          </div>
        </>
      ) : (
        <form onSubmit={save}>
          <label>
            {t("Paste your key")}
            <input
              type="password"
              autoComplete="off"
              spellCheck={false}
              placeholder={p.example}
              value={key}
              disabled={busy}
              onChange={(e) => setKey(e.target.value)}
            />
          </label>
          <p className="hint">{t(p.promise, { store })}</p>
          <div className="row">
            <button disabled={busy || !key.trim()}>{t("Save and test")}</button>
            {replacing && (
              <button type="button" className="quiet" disabled={busy} onClick={() => setReplacing(false)}>
                {t("Keep the old key")}
              </button>
            )}
          </div>
        </form>
      )}
      <p role="status" className={result ? (result.ok ? "good" : "error") : "hint"}>
        {busy ? t(p.asking) : result?.text}
      </p>
    </section>
  );
}

export function Settings() {
  const { client, hasKey, hasMeshyKey, claude, language } = useStore();
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => dialog.current?.showModal(), []);

  return (
    <dialog ref={dialog} aria-label={t("Settings")} onClose={() => useStore.setState({ settingsOpen: false })}>
      <section aria-label={t("Language (Język)")}>
        <label>
          {t("Language (Język)")}
          <select value={language} onChange={(e) => changeLanguage(e.target.value as Language)}>
            <option value="pl">Polski</option>
            <option value="en">English</option>
          </select>
        </label>
      </section>
      <KeySection
        key={claude.model}
        heading="Anthropic API key"
        about="Claude compares your photos with the model. You pay Anthropic directly for what you use. Create a key in the Claude Console under API keys."
        promise="It is stored in the {store} and only ever sent to Anthropic."
        asking="Asking Anthropic…"
        example="sk-ant-…"
        works={{ saved: "Key saved. It works with this model.", tested: "Connected. The key works with this model." }}
        stored={hasKey}
        onStored={(saved) => useStore.setState({ hasKey: saved })}
        save={(key) => client!.saveKey(key)}
        remove={() => client!.removeKey()}
        test={() => client!.testKey(claude.model).then(() => undefined)}
      />
      <section aria-label={t("Model")}>
        <h2>{t("Model")}</h2>
        {(Object.keys(MODELS) as ClaudeModel[]).map((m) => (
          <label key={m} className="check">
            <input
              type="radio"
              name="model"
              checked={claude.model === m}
              onChange={() => changeClaude({ model: m })}
            />
            <span>
              {MODELS[m].name}
              <small>{t(MODELS[m].hint)}</small>
            </span>
          </label>
        ))}
        <label className="check">
          <input
            type="checkbox"
            checked={claude.fallback}
            onChange={(e) => changeClaude({ fallback: e.target.checked })}
          />
          <span>{t("Let another Claude model step in")}<small>{t("Now and then a model declines a harmless picture. The second try is paid for as well.")}</small>
          </span>
        </label>
      </section>
      <KeySection
        heading="Meshy API key"
        about="Only needed if you want Meshy to make hands, shoes or hair. Meshy takes credits from your account, and its API needs a paid plan. Create a key on meshy.ai in the API settings."
        promise="It is stored in the {store} and only ever sent to Meshy."
        asking="Asking Meshy…"
        example="msy_…"
        works={{ saved: "Key saved.", tested: "Connected." }}
        stored={hasMeshyKey}
        onStored={(saved) => useStore.setState({ hasMeshyKey: saved })}
        save={(key) => client!.saveMeshyKey(key)}
        remove={() => client!.removeMeshyKey()}
        test={async () => t("Connected. Credits on your account: {credits}.", { credits: num(await client!.meshyBalance()) })}
      />
      <button className="quiet" onClick={() => dialog.current?.close()}>{t("Close")}</button>
    </dialog>
  );
}
