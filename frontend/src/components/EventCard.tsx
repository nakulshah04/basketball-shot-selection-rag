import type { ActualShot, GameEvent } from "../types";

function clock(seconds?: number | null) {
  if (seconds == null) return "-";
  const s = Math.round(seconds);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

export default function EventCard({
  event,
  actual,
}: {
  event: GameEvent;
  actual?: ActualShot | null;
}) {
  return (
    <section className="panel">
      <div className="panel-header">
        <h2>{event.player ? `${event.player} has the ball` : "Live Game State"}</h2>
        <span className="chip">{event.location}</span>
      </div>
      <div className="stat-grid">
        <div>
          <span>Shot Clock</span>
          <strong>{Math.round(event.shot_clock)}s</strong>
        </div>
        <div>
          <span>Score Diff</span>
          <strong>
            {event.score_diff > 0 ? `+${event.score_diff}` : event.score_diff}
          </strong>
        </div>
        <div>
          <span>Defender</span>
          <strong>{event.defender_distance_ft.toFixed(1)} ft</strong>
        </div>
        {event.period != null && (
          <div>
            <span>Game Clock</span>
            <strong>
              Q{event.period} {clock(event.game_clock)}
            </strong>
          </div>
        )}
      </div>
      {actual && (
        <p className="actual">
          What happened: <strong>{actual.shot}</strong> ({actual.action_type}),{" "}
          <span className={actual.made ? "result made" : "result missed"}>
            {actual.made ? "made" : "missed"}
          </span>
          {actual.known && (!actual.known.defender || !actual.known.shot_clock) && (
            <small> Defender and shot clock aren't in public shot data, so neutral values are used.</small>
          )}
        </p>
      )}
    </section>
  );
}
