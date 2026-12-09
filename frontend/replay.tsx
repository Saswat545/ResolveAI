import { useEffect, useState } from "react";
type Entry = { id: string; question: string };
type Replay = {
  decision: string;
  status: string;
  attempts: {
    model: string;
    archived_adherence: boolean;
    checks: { text: string; citation: string; relation: string }[];
    passages: Record<string, string>;
  }[];
};
export default function ReplayPanel() {
  const [entries, setEntries] = useState<Entry[]>([]),
    [key, select] = useState(""),
    [result, show] = useState<Replay>(),
    [busy, wait] = useState(false),
    [error, fail] = useState("");
  useEffect(() => {
    let alive = true;
    fetch("/api/replay")
      .then(async (r) => {
        if (!r.ok) throw Error("Rebuild the local replay snapshot.");
        const v: Entry[] = await r.json();
        if (alive) {
          setEntries(v);
          select(v[0]?.id ?? "");
        }
      })
      .catch((e) => {
        if (alive) fail(e.message);
      });
    return () => {
      alive = false;
    };
  }, []);
  async function run() {
    wait(true);
    show(undefined);
    fail("");
    try {
      const r = await fetch("/api/replay/" + key);
      if (!r.ok) throw Error((await r.json()).detail);
      show(await r.json());
    } catch (e) {
      fail(String(e));
    } finally {
      wait(false);
    }
  }
  return (
    <article>
      <small>Recorded two-model responses</small>
      <h2>Replay an archived ticket</h2>
      <p>
        The trained router selects a recorded response. The local verifier
        checks each sentence against the original documentation.
      </p>
      <label htmlFor="archived-ticket">Archived ticket</label>
      <select
        id="archived-ticket"
        value={key}
        onChange={(e) => {
          select(e.target.value);
          show(undefined);
        }}
      >
        {entries.map((r) => (
          <option key={r.id} value={r.id}>
            {r.question}
          </option>
        ))}
      </select>
      <button className="primary" onClick={run} disabled={busy || !key}>
        {busy ? "Replaying…" : "Run replay"}
      </button>
      {error && <p role="alert">{error}</p>}
      {result && (
        <section aria-live="polite">
          <h3>
            {result.decision} · {result.status}
          </h3>
          {result.attempts.map((a) => (
            <details key={a.model}>
              <summary>
                {a.model} · {a.checks.length} checks
              </summary>
              {a.checks.map((c, i) => (
                <blockquote key={i}>
                  <small>{c.relation}</small>
                  <p>{c.text}</p>
                  <details>
                    <summary>Cited evidence</summary>
                    <p>{a.passages[c.citation]}</p>
                  </details>
                </blockquote>
              ))}
            </details>
          ))}
        </section>
      )}
    </article>
  );
}
