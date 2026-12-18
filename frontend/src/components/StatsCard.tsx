import type { OptionStats } from "../types";

const MAX_POINTS = 2;

export default function StatsCard({
  stats,
  pick,
  objective,
  basis,
}: {
  stats: OptionStats[];
  pick?: string;
  objective?: string;
  basis?: string;
}) {
  return (
    <section className="panel stats-panel">
      <div className="panel-header">
        <div>
          <p className="section-kicker">The numbers behind the pick</p>
          <h2>Points per shot by option</h2>
        </div>
        {objective && <span className="chip">{objective}</span>}
      </div>
      {stats.length === 0 ? (
        <p className="muted">Waiting for comparable attempts...</p>
      ) : (
        <ul className="ev-list">
          {stats.map((row) => (
            <li key={row.shot} className={row.shot === pick ? "ev-row pick" : "ev-row"}>
              <span className="ev-label">{row.shot}</span>
              <div className="ev-track" aria-hidden="true">
                <div
                  className="ev-range"
                  style={{
                    left: `${(row.low / MAX_POINTS) * 100}%`,
                    width: `${(Math.max(row.high - row.low, 0.01) / MAX_POINTS) * 100}%`,
                  }}
                />
                <div
                  className="ev-point"
                  style={{ left: `${(row.points_per_shot / MAX_POINTS) * 100}%` }}
                />
              </div>
              <span className="ev-value">
                {row.points_per_shot.toFixed(2)}
                <small>
                  {(row.fg * 100).toFixed(1)}% · {row.attempts} att
                </small>
              </span>
            </li>
          ))}
        </ul>
      )}
      {basis && <p className="source-note">Based on {basis}. Bars show the 90% range.</p>}
    </section>
  );
}
