export interface GameEvent {
  shot_clock: number;
  score_diff: number;
  defender_distance_ft: number;
  location: string;
  period?: number | null;
  game_clock?: number | null;
  player?: string | null;
}

export interface Decision {
  shot: string;
  explanation: string;
  confidence: number;
}

export interface Critique {
  valid: boolean;
  reason: string;
}

export interface StreamError {
  message: string;
  detail?: string;
}

export interface Evidence {
  source: string;
  source_id: string;
  player: string;
  location: string;
  shot_type: string;
  made: boolean;
  text: string;
}

export interface StreamPayload {
  status?: string;
  event?: GameEvent;
  decision?: Decision | string;
  critique?: Critique | string;
  evidence?: Evidence[];
  error?: StreamError;
}
