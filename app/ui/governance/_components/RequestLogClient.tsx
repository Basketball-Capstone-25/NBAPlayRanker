"use client";

// UI Layer — analyst request log (SCRUM-494 / UC17).
// Lists recent API calls (who, what, when) with user, endpoint and date filters and paging.

import { FormEvent, useEffect, useRef, useState } from "react";
import {
  fetchRequestLog,
  REQUEST_LOG_PAGE_SIZE,
  RequestLogForbiddenError,
  type RequestLogFilters,
  type RequestLogPage,
} from "../../../services/request-log";
import styles from "./RequestLog.module.css";
import workspace from "../../data-explorer/AnalystWorkspace.module.css";

type Status = "loading" | "ready" | "error";

const EMPTY: RequestLogFilters = { user: "", endpoint: "", dateFrom: "", dateTo: "" };

function formatTime(iso: string): string {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? iso : date.toLocaleString();
}

/** Analyst view of recent API requests with filters and paging. */
export default function RequestLogClient() {
  const [draft, setDraft] = useState<RequestLogFilters>(EMPTY);
  const [applied, setApplied] = useState<RequestLogFilters>(EMPTY);
  const [page, setPage] = useState(1);
  const [result, setResult] = useState<RequestLogPage | null>(null);
  const [status, setStatus] = useState<Status>("loading");
  const [message, setMessage] = useState("");
  const [showQuery, setShowQuery] = useState(false);
  const inFlight = useRef<AbortController | null>(null);

  useEffect(() => {
    inFlight.current?.abort();
    const controller = new AbortController();
    inFlight.current = controller;
    setStatus("loading");
    fetchRequestLog({ ...applied, page, pageSize: REQUEST_LOG_PAGE_SIZE }, controller.signal)
      .then((data) => {
        if (controller.signal.aborted) return;
        setResult(data);
        setStatus("ready");
      })
      .catch((error: unknown) => {
        if (controller.signal.aborted) return;
        setResult(null);
        setStatus("error");
        setMessage(
          error instanceof RequestLogForbiddenError
            ? error.message
            : error instanceof Error
            ? error.message
            : "Could not load the request log."
        );
      });
    return () => controller.abort();
  }, [applied, page]);

  // The To date must not come before the From date.
  const badRange = Boolean(draft.dateFrom && draft.dateTo && draft.dateTo < draft.dateFrom);

  function search(event: FormEvent) {
    event.preventDefault();
    if (badRange) return;
    setPage(1);
    setApplied({ ...draft });
  }

  function clear() {
    setDraft(EMPTY);
    setPage(1);
    setApplied(EMPTY);
  }

  const items = result?.items ?? [];
  const totalPages = result?.total != null ? Math.max(1, Math.ceil(result.total / REQUEST_LOG_PAGE_SIZE)) : null;

  return (
    <div className={`${styles.page} ${workspace.workspace}`} aria-label="Request log">
      <header className={workspace.header}>
        <h1 className={styles.title}>Request Log</h1>
      </header>

      <form className={`card ${styles.filters}`} onSubmit={search} aria-label="Filter the request log">
        <label className={styles.field}>
          User email contains
          <input className={styles.input} value={draft.user} maxLength={320} placeholder="coach@"
                 onChange={(e) => setDraft({ ...draft, user: e.target.value })} />
        </label>
        <label className={styles.field}>
          Endpoint contains
          <input className={styles.input} value={draft.endpoint} maxLength={200} placeholder="/rank-plays"
                 onChange={(e) => setDraft({ ...draft, endpoint: e.target.value })} />
        </label>
        <label className={styles.field}>
          From (UTC)
          <input className={styles.input} type="date" value={draft.dateFrom}
                 onChange={(e) => setDraft({ ...draft, dateFrom: e.target.value })} />
        </label>
        <label className={styles.field}>
          To (UTC)
          <input className={styles.input} type="date" value={draft.dateTo}
                 onChange={(e) => setDraft({ ...draft, dateTo: e.target.value })} />
        </label>
        <div className={styles.actions}>
          <button className={`${styles.button} ${styles.primary}`} type="submit" disabled={badRange}>Search</button>
          <button className={styles.button} type="button" onClick={clear}>Clear</button>
        </div>
        {badRange ? <p className={styles.error} role="alert">The To date must be on or after the From date.</p> : null}
      </form>

      <div className={styles.tableTools}>
        <div className={styles.status} role="status" aria-live="polite">
          {status === "loading" ? "Loading requests…" : null}
          {status === "ready" && result
            ? result.total === 0
              ? "No requests match these filters."
              : `${result.total ?? items.length} request${result.total === 1 ? "" : "s"} • page ${result.page}${totalPages ? ` of ${totalPages}` : ""}`
            : null}
        </div>
        <label className={styles.queryToggle}>
          <input type="checkbox" checked={Boolean(applied.errorsOnly)} data-testid="errors-only"
                 onChange={event => {
                   const errorsOnly = event.target.checked;
                   setDraft(value => ({ ...value, errorsOnly }));
                   setApplied(value => ({ ...value, errorsOnly }));
                   setPage(1);
                 }} />
          Errors only
        </label>
        <label className={styles.queryToggle}>
          <input type="checkbox" checked={showQuery} onChange={event => setShowQuery(event.target.checked)} />
          Show query parameters
        </label>
      </div>

      {status === "error" ? <div className={styles.error} role="alert">{message}</div> : null}

      {status !== "error" && items.length > 0 ? (
        <div className={styles.tableWrap}>
          <table className={styles.table}>
            <thead>
              <tr>
                <th scope="col" aria-sort="descending">Time (local)</th><th scope="col">User and role</th><th scope="col">Request</th>
                {showQuery && <th scope="col">Query parameters</th>}<th scope="col">Status</th><th scope="col">Duration (ms)</th>
              </tr>
            </thead>
            <tbody>
              {items.map((row) => (
                <tr key={row.id}>
                  <td>{formatTime(row.created_at)}</td>
                  <td>{row.user_email ?? "—"}<span className={styles.role}>{row.user_role}</span></td>
                  <td><span className={styles.method}>{row.method}</span> {row.endpoint}</td>
                  {showQuery && <td className={styles.query}>{row.query || "—"}</td>}
                  <td className={row.status_code >= 400 ? styles.bad : undefined}>{row.status_code}</td>
                  <td>{row.duration_ms}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}

      <div className={styles.pager}>
        <button className={styles.button} type="button" disabled={page <= 1 || status === "loading"}
                onClick={() => setPage((p) => Math.max(1, p - 1))}>
          Previous
        </button>
        <button className={styles.button} type="button" disabled={!result?.has_next || status === "loading"}
                onClick={() => setPage((p) => p + 1)}>
          Next
        </button>
      </div>
    </div>
  );
}
