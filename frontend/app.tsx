import ReplayPanel from "./replay";
import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";

type Claim = {
  text: string;
  citation: string;
  relation: string;
  confidence: number;
};
type Step = {
  stage: string;
  query?: string;
  rejected?: { id: string; score: number; excerpt: string }[];
  evidence?: Scores;
  archive_probabilities?: Scores;
  live_probabilities?: Scores;
  policy?: string;
  checks?: Claim[];
  tier?: string;
};
type Scores = Record<string, number>;
type Result = {
  request_id: string;
  status: string;
  latency_ms: number;
  claims: Claim[];
  passages: { id: string; text: string; score: number }[];
  trace: Step[];
  usage: {
    tier: string;
    tokens: { totalTokenCount?: number; estimated_cost_inr?: number };
  }[];
};
type Model = {
  selected: string;
  validation_examples: number;
  candidates: Record<string, { macro_f1: number }>;
};
type Reports = {
  training: Record<string, Model>;
  retrieval: { scores: Record<string, Scores> };
  routing: { strategies: Record<string, Scores> };
  controller?: { systems: Record<string, Scores> };
};
type Monitoring = {
  summary: Record<string, number | null>;
  events: {
    id?: string;
    status: string;
    latency_ms?: number;
    feedback?: string;
  }[];
};
const tabs = [
  "Support workspace",
  "Evidence explorer",
  "Routing inspector",
  "Experiments",
  "Monitoring",
];
const sample =
  "Why does the other instance of my multi-instance qmgr seem to hang after a failover? Queue manager will not start after failover.";
async function api<T>(url: string, body?: unknown): Promise<T> {
  const res = await fetch(
    url,
    body === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
  );
  if (!res.ok) throw Error((await res.json()).detail || "Request failed.");
  return res.json();
}
function Measures({ values }: { values: Scores }) {
  return (
    <dl>
      {Object.entries(values).map(([k, v]) => (
        <div key={k}>
          <dt>{k}</dt>
          <dd>
            <meter value={v} min={0} max={1} /> {(100 * v).toFixed(1)}%
          </dd>
        </div>
      ))}
    </dl>
  );
}
function Comparison({
  title,
  subtitle,
  rows,
  columns,
}: {
  title: string;
  subtitle: string;
  rows: Record<string, Scores>;
  columns: [string, string][];
}) {
  return (
    <article>
      <small>{subtitle}</small>
      <h2>{title}</h2>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Method</th>
              {columns.map(([k, label]) => (
                <th key={k}>{label}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {Object.entries(rows).map(([k, r]) => (
              <tr key={k}>
                <td>{k.replaceAll("_", " ")}</td>
                {columns.map(([field]) => (
                  <td key={field}>{r[field]?.toFixed(3) ?? "—"}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </article>
  );
}
function Experiments({ r }: { r: Reports }) {
  return (
    <>
      <Comparison
        title="Retrieval comparison"
        subtitle="Held-out annotated passages"
        rows={r.retrieval.scores}
        columns={[
          ["recall_at_5", "Recall@5"],
          ["mrr_at_5", "MRR@5"],
        ]}
      />
      <Comparison
        title="Routing replay"
        subtitle="Archived outcomes · illustrative cost units"
        rows={r.routing.strategies}
        columns={[
          ["coverage", "Coverage"],
          ["adherent_per_ticket", "Adherent / ticket"],
          ["illustrative_units_per_ticket", "Units / ticket"],
        ]}
      />
      {r.controller && (
        <Comparison
          title="Controller ablations"
          subtitle="Local extractive workflow"
          rows={r.controller.systems}
          columns={[
            ["coverage", "Coverage"],
            ["relevant_citation_per_ticket", "Relevant citation / ticket"],
          ]}
        />
      )}
      {["evidence", "archive_router", "question_router"].map((k) => (
        <article key={k}>
          <small>{r.training[k].validation_examples} validation examples</small>
          <h2>{k.replaceAll("_", " ")}</h2>
          <p>Validation macro F1 · selected {r.training[k].selected}</p>
          <Measures
            values={Object.fromEntries(
              Object.entries(r.training[k].candidates).map(([name, v]) => [
                name,
                v.macro_f1,
              ]),
            )}
          />
        </article>
      ))}
    </>
  );
}
function App() {
  const [tab, go] = useState(tabs[0]),
    [q, setQ] = useState(""),
    [ticket, setTicket] = useState(""),
    [error, fail] = useState(""),
    [rating, rate] = useState(""),
    [busy, wait] = useState(false);
  const [result, show] = useState<Result>(),
    [reports, setReports] = useState<Reports>(),
    [monitor, setMonitor] = useState<Monitoring>();
  useEffect(() => {
    let live = true;
    fail("");
    if (tab === tabs[3])
      api<Reports>("/api/experiments")
        .then((v) => {
          if (live) setReports(v);
        })
        .catch((e) => {
          if (live) fail(e.message);
        });
    if (tab === tabs[4])
      api<Monitoring>("/api/monitoring")
        .then((v) => {
          if (live) setMonitor(v);
        })
        .catch((e) => {
          if (live) fail(e.message);
        });
    return () => {
      live = false;
    };
  }, [tab]);
  async function run() {
    wait(true);
    rate("");
    fail("");
    show(undefined);
    setTicket(q.trim());
    try {
      show(await api<Result>("/api/support", { question: q.trim() }));
    } catch (e) {
      fail(String(e));
    } finally {
      wait(false);
    }
  }
  async function feedback(value: string) {
    try {
      await api("/api/feedback/" + result?.request_id, { rating: value });
      rate(value);
    } catch (e) {
      fail(String(e));
    }
  }
  return (
    <main>
      <aside>
        <strong className="brand">
          <img src={"/resolveai.png"} width="37" height="37" alt="" /> ResolveAI
        </strong>
        <nav aria-label="Workspace">
          {tabs.map((t) => (
            <button
              key={t}
              aria-current={tab === t ? "page" : undefined}
              onClick={() => go(t)}
            >
              {t}
            </button>
          ))}
        </nav>
        <a className="repo-link" href="https://github.com/Saswat545/ResolveAI">
          View source on GitHub
        </a>
      </aside>
      <section className="sheet">
        <header>
          <h1>{tab}</h1>
          {tab === tabs[0] && (
            <p>
              Investigate technical issues against source documentation. Follow
              the evidence behind each response.
            </p>
          )}
        </header>
        {error && <p role="alert">{error}</p>}
        {tab === tabs[0] && (
          <>
            <div className="ticket-grid">
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  run();
                }}
              >
                <label htmlFor="ticket">Support ticket</label>
                <textarea
                  id="ticket"
                  maxLength={2400}
                  value={q}
                  onChange={(e) => setQ(e.target.value)}
                  placeholder="Describe the error, product and version…"
                />
                <footer>
                  <button type="button" onClick={() => setQ(sample)}>
                    Use example ticket
                  </button>
                  <button
                    className="primary"
                    disabled={busy || q.trim().length < 4}
                  >
                    {busy ? "Investigating…" : "Investigate ticket"}
                  </button>
                </footer>
              </form>
              <section className="workflow" aria-label="Investigation workflow">
                <h2>What happens to your ticket</h2>
                <ol>
                  <li>
                    <strong>Retrieve documentation</strong>
                    <span>Find and rank relevant passages.</span>
                  </li>
                  <li>
                    <strong>Assess the evidence</strong>
                    <span>
                      Try one query rewrite when evidence falls short.
                    </span>
                  </li>
                  <li>
                    <strong>Verify the response</strong>
                    <span>Show a cited excerpt or ask for more detail.</span>
                  </li>
                </ol>
              </section>
            </div>
            {result && (
              <article aria-live="polite">
                <small>{result.latency_ms.toLocaleString()} ms</small>
                <h2>
                  {result.status === "answered"
                    ? result.usage[0]?.tier === "extractive"
                      ? "Source excerpt"
                      : "Verified response"
                    : "More evidence needed"}
                </h2>
                <b>{ticket}</b>
                {result.claims.length ? (
                  result.claims.map((c) => (
                    <blockquote key={c.text}>
                      {c.text}
                      <button onClick={() => go(tabs[1])}>
                        Inspect citation {c.citation.slice(0, 8)}
                      </button>
                    </blockquote>
                  ))
                ) : (
                  <p>
                    Include the exact error message, product version and steps
                    that led to the issue.
                  </p>
                )}
                <p>
                  {result.usage
                    .map((u) =>
                      u.tier === "extractive"
                        ? "Local extraction · ₹0 API cost"
                        : u.tier +
                          " · " +
                          (u.tokens.totalTokenCount ?? "unknown") +
                          " tokens · ₹" +
                          (u.tokens.estimated_cost_inr?.toFixed(4) ??
                            "unknown"),
                    )
                    .join(" / ")}
                </p>
                <footer>
                  <small>
                    {rating ? "Feedback saved" : "Was this result helpful?"}
                  </small>
                  <div>
                    {["helpful", "unhelpful"].map((v) => (
                      <button
                        key={v}
                        aria-pressed={rating === v}
                        onClick={() => feedback(v)}
                      >
                        {v}
                      </button>
                    ))}
                  </div>
                </footer>
              </article>
            )}
          </>
        )}
        {tab === tabs[2] && <ReplayPanel />}
        {tab === tabs[1] && !result && (
          <article>
            <h2>No ticket investigated yet</h2>
            <button onClick={() => go(tabs[0])}>Open support workspace</button>
          </article>
        )}
        {tab === tabs[1] &&
          result?.passages.map((p) => (
            <article key={p.id}>
              <small>
                Passage {p.id.slice(0, 10)} · word offset {p.id.split(":")[1]} ·
                reranker score {p.score.toFixed(2)}
              </small>
              <p>{p.text}</p>
            </article>
          ))}
        {tab === tabs[1] &&
          result?.trace
            .filter((s) => s.rejected?.length)
            .map((s, i) => (
              <article key={i}>
                <details>
                  <summary>Excluded passages · retrieval {i + 1}</summary>
                  {s.rejected?.map((p) => (
                    <blockquote key={p.id}>
                      <small>
                        {p.id.slice(0, 10)} · reranker score{" "}
                        {p.score.toFixed(2)}
                      </small>
                      <p>{p.excerpt}</p>
                    </blockquote>
                  ))}
                </details>
              </article>
            ))}
        {tab === tabs[2] &&
          result?.trace.map((s, i) => (
            <article key={i}>
              <small>Step {i + 1}</small>
              <h2>{s.stage}</h2>
              <p>{s.query || s.policy || s.tier}</p>
              {s.evidence && <Measures values={s.evidence} />}{" "}
              {s.archive_probabilities && (
                <>
                  <h3>Archived model predictions</h3>
                  <Measures values={s.archive_probabilities} />
                </>
              )}
              {s.live_probabilities && (
                <Measures values={s.live_probabilities} />
              )}{" "}
              {s.checks?.map((c) => (
                <p key={c.text}>
                  {c.relation} · {(100 * c.confidence).toFixed(1)}% — {c.text}
                </p>
              ))}
            </article>
          ))}
        {tab === tabs[3] && reports && <Experiments r={reports} />}
        {tab === tabs[4] && monitor && (
          <article>
            <small>Current server session · latest 500 events</small>
            <h2>{monitor.events.length} requests</h2>
            <dl>
              {Object.entries(monitor.summary)
                .filter(([k]) => k !== "requests")
                .map(([k, v]) => (
                  <div key={k}>
                    <dt>{k.replaceAll("_", " ")}</dt>
                    <dd>{v?.toFixed(2) ?? "—"}</dd>
                  </div>
                ))}
            </dl>
            <table>
              <thead>
                <tr>
                  <th>Outcome</th>
                  <th>Latency</th>
                  <th>Feedback</th>
                </tr>
              </thead>
              <tbody>
                {monitor.events
                  .slice()
                  .reverse()
                  .map((e, i) => (
                    <tr key={e.id ?? i}>
                      <td>{e.status}</td>
                      <td>{e.latency_ms ?? "—"} ms</td>
                      <td>{e.feedback ?? "—"}</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </article>
        )}
      </section>
    </main>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
