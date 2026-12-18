"""WebSocket stream: random situations, or a recorded game replayed shot by shot.

For each event the client gets two messages: the numbers first (``preview``,
milliseconds), then the full decision with the model's explanation.

    ws://host/ws/realtime                     random situations
    ws://host/ws/realtime?mode=replay         the latest game in the shot data
    ws://host/ws/realtime?mode=replay&game_id=SYN00399
"""

import asyncio
import json

from fastapi import WebSocket, WebSocketDisconnect

from backend.agents.decision_graph import quick_decision, run_agent
from backend.api.schemas import GameSituation
from backend.config import get_settings
from backend.realtime.event_generator import random_event_stream
from backend.realtime.replay import replay_stream

settings = get_settings()


async def _events(mode: str, game_id: str | None):
    if mode == "replay":
        async for event in replay_stream(settings.shot_data_csv, game_id, delay=settings.event_delay_seconds):
            yield event["situation"], event["actual"]
    else:
        async for situation in random_event_stream(delay=settings.event_delay_seconds):
            yield situation, None


async def realtime_endpoint(websocket: WebSocket):
    await websocket.accept()
    mode = websocket.query_params.get("mode", "random")
    game_id = websocket.query_params.get("game_id")
    await websocket.send_text(json.dumps({"status": "connected", "mode": mode}))

    try:
        async for raw_situation, actual in _events(mode, game_id):
            situation = GameSituation(**raw_situation)
            payload_situation = situation.model_dump(exclude_none=True)
            event = {k: v for k, v in payload_situation.items() if k != "exclude_game_id"}
            try:
                preview = await asyncio.to_thread(quick_decision, payload_situation)
                await websocket.send_text(json.dumps({"event": event, "actual": actual, "preview": preview}))
                result = await asyncio.to_thread(run_agent, situation.to_query(), payload_situation)
            except Exception as exc:
                await websocket.send_text(json.dumps({
                    "event": event,
                    "error": {"message": "Agent inference failed", "detail": str(exc)},
                }))
                continue

            await websocket.send_text(json.dumps({
                "event": event,
                "actual": actual,
                "decision": result.get("decision"),
                "critique": result.get("critique"),
                "evidence": result.get("evidence", []),
                "stats": result.get("stats", []),
                "objective": result.get("objective"),
                "basis": result.get("basis"),
            }))

    except (WebSocketDisconnect, RuntimeError):
        # RuntimeError: starlette raises it when sending after the client closed
        print("Client disconnected from realtime stream")
