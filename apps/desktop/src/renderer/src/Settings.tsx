import type { ClaudeModel } from "@scan/api-types";
import { type FormEvent, useEffect, useRef, useState } from "react";
import { fromEngine, type Language, t, type Text } from "../../i18n";
import { changeClaude, changeLanguage, useStore } from "./store";

export const MODELS: Record<ClaudeModel, { name: string; hint: Text }> = {
  "claude-sonnet-5-6": { name: "Claude Sonnet 5.6", hint: "Good and affordable. The usual choice." },
  "claude-opus-5-6": {
    name: "Claude Opus 5.6",
    hint: "More capable, about twice the price. Anthropic keeps what you send for 30 days.",
  },
};
const STORE: Text = navigator.userAgent.includes("Windows") ? "Windows Credential Manager" : "macOS Keychain";

/** The key goes to the engine, which hands it to the system's own store. It never comes back. */
export function Settings() {
  const { client, hasKey, claude, language } = useStore();
  const store = t(STORE);
  const dialog = useRef<HTMLDialogElement>(null);
  const [key, setKey] = useState("");
  const [replacing, setReplacing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<{ ok: boolean; text: string } | null>(null);
  useEffect(() => dialog.current?.showModal(), []);

  async function act(action: () => Promise<{ saved: boolean }>, done: string) {
    setBusy(true);
    setResult(null);
    try {
      const { saved } = await action();
      useStore.setState({ hasKey: saved });
      setResult({ ok: true, text: done });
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
      await client!.saveKey(typed);
      setReplacing(false);
      useStore.setState({ hasKey: true });
      return client!.testKey(claude.model);
    }, t("Key saved. It works with this model."));
  }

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
      <section aria-label={t("Anthropic API key")}>
        <h2>{t("Anthropic API key")}</h2>
        <p className="hint">
          {t("Claude compares your photos with the model. You pay Anthropic directly for what you use. Create a key in the Claude Console under API keys.")}
        </p>
        {hasKey && !replacing ? (
          <>
            <p>{t("A key is saved in the {store}.", { store })}</p>
            <div className="row">
              <button disabled={busy} onClick={() => void act(() => client!.testKey(claude.model), t("Connected. The key works with this model."))}>
                {t("Test connection")}
              </button>
              <button className="quiet" disabled={busy} onClick={() => setReplacing(true)}>{t("Replace")}</button>
              <button className="quiet" disabled={busy} onClick={() => void act(() => client!.removeKey(), t("The key was removed."))}>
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
                placeholder="sk-ant-…"
                value={key}
                disabled={busy}
                onChange={(e) => setKey(e.target.value)}
              />
            </label>
            <p className="hint">{t("It is stored in the {store} and only ever sent to Anthropic.", { store })}</p>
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
          {busy ? t("Asking Anthropic…") : result?.text}
        </p>
      </section>
      <section aria-label={t("Model")}>
        <h2>{t("Model")}</h2>
        {(Object.keys(MODELS) as ClaudeModel[]).map((m) => (
          <label key={m} className="check">
            <input
              type="radio"
              name="model"
              checked={claude.model === m}
              onChange={() => {
                changeClaude({ model: m });
                setResult(null);
              }}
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
      <button className="quiet" onClick={() => dialog.current?.close()}>{t("Close")}</button>
    </dialog>
  );
}
