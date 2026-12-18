"""The full agent as an evaluation recommender, built on training shots only."""

from __future__ import annotations

from backend.agents.decision_graph import build_pipeline, run_agent
from backend.api.schemas import GameSituation
from backend.evaluation.recommenders import Recommendation
from backend.rag.build_corpus import build_documents


class AgentRecommender:
    def __init__(self, train, k: int = 300, kind: str | None = None, name: str = "agent"):
        self.name = name
        self.pipeline = build_pipeline(build_documents(train), kind=kind, k=max(k, 300))

    def recommend(self, situation: dict) -> Recommendation:
        game_situation = GameSituation(**situation)
        result = run_agent(game_situation.to_query(), situation, self.pipeline)
        decision = result["decision"]
        return Recommendation(
            shot=decision["shot"],
            confidence=decision["confidence"],
            explanation=decision["explanation"],
            evidence_text=result["evidence_text"],
            retrieved_ids=[hit.id for hit in result["hits"]],
            expected_points={row["shot"]: row["points_per_shot"] for row in result["stats"]},
        )


class StatsOnlyRecommender(AgentRecommender):
    """Same retrieval and numbers, no model: isolates what the LLM adds."""

    def recommend(self, situation: dict) -> Recommendation:
        from backend.reasoning.shot_stats import decide, option_table, table_markdown, template_explanation

        query = GameSituation(**situation).to_query()
        hits = self.pipeline.retriever.search(query, k=self.pipeline.k, situation=situation)
        table = option_table([h.metadata for h in hits], self.pipeline.priors, situation, self.pipeline.adjuster)
        decision = decide(table, situation)
        return Recommendation(
            shot=decision.shot,
            confidence=decision.confidence,
            explanation=template_explanation(decision),
            evidence_text=table_markdown(table),
            retrieved_ids=[h.id for h in hits],
            expected_points={row.shot: row.points_per_shot for row in table},
        )
