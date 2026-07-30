import { Link } from 'react-router-dom'
import { useRuns } from '../api/hooks'
import { fmtPct } from '../lib/format'

export function RunsHome() {
  const runs = useRuns()
  return (
    <div className="stack">
      <header>
        <p className="eyebrow">Steps 4–5 · Monitor and read out</p>
        <h1 className="page-title">Runs</h1>
        <p className="page-lede">
          Every launched evaluation run, with its live state counters. Open the monitor while a run
          is in flight; open results once trials are scored.
        </p>
      </header>
      <div className="row">
        <Link to="/runs/new" className="btn primary">
          Design a new run
        </Link>
      </div>
      {runs.isLoading && <p className="muted">Loading runs…</p>}
      {runs.isError && (
        <div className="card">Could not load runs — is the API service running?</div>
      )}
      {runs.data && runs.data.length === 0 && (
        <div className="card">No runs yet. Design one from approved scenarios.</div>
      )}
      {runs.data && runs.data.length > 0 && (
        <div className="card">
          <table className="data">
            <thead>
              <tr>
                <th>Run</th>
                <th>Created</th>
                <th>Trials</th>
                <th>States</th>
                <th>Rerun rate</th>
                <th>Failed infra</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {runs.data.map((r) => (
                <tr key={r.run_id}>
                  <td className="mono">{r.run_id}</td>
                  <td className="muted">{new Date(r.created_at).toLocaleString()}</td>
                  <td>{r.trials}</td>
                  <td className="mono small">
                    {Object.entries(r.states)
                      .map(([s, n]) => `${s}:${n}`)
                      .join(' ')}
                  </td>
                  <td>{fmtPct(r.rerun_rate)}</td>
                  <td>{r.failed_infra}</td>
                  <td>
                    <Link to={`/runs/${r.run_id}/monitor`}>Monitor</Link>
                    {' · '}
                    <Link to={`/runs/${r.run_id}/results`}>Results</Link>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}
