# Basketball Shot Selection Coach

I built this as an experiment in making an LLM useful during a basketball
possession instead of merely conversational. Given a live game situation, it
retrieves comparable recorded attempts, recommends a shot type, and shows the
evidence behind that recommendation in a local dashboard.

This is a portfolio prototype, not a coaching system. A good recommendation is
only as good as the available shot data: it does not see a game, understand a
playbook, or replace a coach's judgment.

## Architecture

Each situation goes through retrieve -> stats -> explain -> check:

1. **Retrieve** comparable attempts. The default retriever is a hand-built
   feature kNN over defender distance, shot clock and score margin; BM25, a
   NumPy vector store (brute force + IVF), RRF hybrid fusion and the original
   LangChain + Chroma path are all swappable (`RETRIEVER=knn|hybrid|chroma`).
2. **Stats**: aggregate the retrieved attempts per option (LAYUP, MIDRANGE,
   3PT) into FG% and points per shot, shrunk toward the league rate when the
   sample is small, and toward the comparable league attempts when a specific
   shooter is named. The pick is made here, in code: best points per shot, or
   win probability on a final possession.
3. **Explain**: the local Ollama model writes the explanation from the stats
   table, with a JSON schema for its output.
4. **Check**: a critic in code verifies the label and that every number in the
   explanation appears in the evidence. A failed check retries with feedback,
   then falls back to a code-written explanation. A model critic is optional
   (`USE_LLM_CRITIC=1`).

- **Realtime**: FastAPI WebSockets. Random situations, or `?mode=replay`
  replays a recorded game shot by shot next to what actually happened. The
  numbers arrive first, the explanation follows.
- **Frontend**: React + TypeScript dashboard with the points-per-shot ranges.
- **LLM**: local Ollama, or `LLM_MODE=stub` to run everything offline.

## Data, honestly

All sources are converted to one canonical schema (feet, seconds, NBA zone
names). Real data comes from NBA Stats through `nba_api`: the shot chart,
play-by-play for the score margin, and tracking splits by closest defender and
shot clock. Public data has no per-shot defender distance or shot clock, so
those come in as aggregates. `shot_data.csv` is a synthetic fixture with a
planted signal, used for tests and evaluation. See
[the data notes](backend/data/README.md).

## Run

```bash
# backend setup
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# build the retrieval corpus (synthetic fixture by default)
python -m backend.rag.build_corpus

# start local model and API
ollama serve
uvicorn backend.app:app          # or LLM_MODE=stub uvicorn backend.app:app

# frontend (add ?mode=replay to the page URL to replay a game)
cd frontend
npm install
npm run dev
```

For the Chroma baseline: `ollama pull nomic-embed-text`, then
`python -m backend.rag.embeddings` and `RETRIEVER=chroma`.

## Evaluation

```bash
python -m backend.evaluation.run_eval --synthetic 60000 \
  --recommenders league_best,bm25_vote,knn_vote,hybrid_vote,stats_knn,stats_hybrid --k 300
LLM_MODE=stub python -m backend.evaluation.run_eval --recommenders agent
```

Older games are the corpus, newer games the test set. Each situation bucket
(defender distance x shot clock) in held-out games is labeled with the best
option's points per shot. Every run is saved to `eval_runs/` and compared with
the previous one.

Results on 60,000 synthetic shots (24 held-out situations, 13 where the best
option clearly beats the runner-up):

| Recommender | Agreement | On clear cases | Regret (pts/shot) | Brier | Retrieval precision@300 |
| --- | --- | --- | --- | --- | --- |
| Always the league-best shot | 0.54 | 0.69 | 0.094 | 0.250 | - |
| BM25, vote over retrieved shots | 0.67 | 0.69 | 0.078 | 0.434 | 0.17 |
| Hybrid (kNN + BM25, RRF), vote | 0.88 | 0.92 | 0.022 | 0.376 | 0.71 |
| Feature kNN, vote | 0.96 | 1.00 | 0.005 | 0.357 | 0.85 |
| **Feature kNN + shrunk stats (the agent's numbers)** | **0.96** | **1.00** | **0.005** | **0.057** | 0.85 |

What this shows: structured retrieval beats text retrieval for numeric
situations, and aggregating with shrinkage is what makes the confidence
trustworthy (Brier 0.06 vs 0.36). Real NBA numbers need a downloaded season.

## Quality Checks

```bash
pytest

cd frontend
npm run build
npm run lint
```

## Next steps

- Download a full season and rerun the evaluation on real games.
- Compare Ollama embeddings in the hand-built vector store (`ollama_vote`).
- A half-court view in the dashboard, colored by points per shot.
- A question-answering mode over stat cards plus scouting text.

## Why was this project interesting for me?

Most LLM demos stop at single-prompt responses with no grounding, validation, or system-level behavior.  
This project goes further by building a **fully agentic, end-to-end decision system**.

Key aspects that make it interesting:

- **Agentic control flow**: Uses LangGraph to orchestrate retrieval, statistics, explanation and a code-based critic, with bounded self-correction.
- **Retrieval built by hand**: BM25, a NumPy vector store with an IVF index, feature kNN and reciprocal rank fusion, measured against the LangChain + Chroma baseline.
- **Retrieval-grounded reasoning**: Decisions come from aggregated, shrunk statistics over retrieved attempts, and every number the model writes is checked against the evidence.
- **Real-time inference**: Streams simulated live game states over WebSockets and performs on-the-fly retrieval, reasoning, and validation for each event.
- **Production-style design**: Separates data ingestion, retrieval, agent logic, evaluation, and presentation layers, mirroring real-world AI system architecture.
- **Zero external API dependency**: Runs entirely on local models, making the system reproducible, cost-free, and robust to rate limits.

The result is a system that behaves more like an intelligent service than a chatbot, emphasizing reliability, grounding, and continuous decision-making.
