import type { Decision, Critique, Preview } from "../types";

export default function DecisionCard({
  decision,
  critique,
  preview,
}: {
  decision?: Decision;
  critique?: Critique;
  preview?: Preview;
}) {
  return (
    <section className="panel decision-panel">
      <div className="panel-header">
        <h2>Agent Decision</h2>
        {critique && (
          <span className={critique.valid ? "chip success" : "chip danger"}>
            {critique.valid ? "Validated" : "Rejected"}
          </span>
        )}
      </div>

      {!decision && preview ? (
        <>
          <div className="decision-main">
            <strong>{preview.shot}</strong>
            <span>{Math.round(preview.confidence * 100)}% confidence</span>
          </div>
          <p className="muted">Writing the explanation...</p>
        </>
      ) : !decision ? (
        <p className="muted">Waiting for the first decision...</p>
      ) : (
        <>
          <div className="decision-main">
            <strong>{decision.shot}</strong>
            <span>{Math.round(decision.confidence * 100)}% confidence</span>
          </div>
          <p>{decision.explanation || "No explanation returned."}</p>
        </>
      )}

      {critique && (
        <p className="critique">{critique.reason || "No critique reason returned."}</p>
      )}
    </section>
  );
}
