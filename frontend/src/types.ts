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
  score?: number;
  retriever?: string;
}

export interface OptionStats {
  shot: string;
  attempts: number;
  makes: number;
  fg: number;
  points_per_shot: number;
  low: number;
  high: number;
  adjusted_by?: string;
}

export interface Preview {
  shot: string;
  confidence: number;
  objective: string;
  basis: string;
  stats: OptionStats[];
}

export interface ActualShot {
  shot: string;
  made: boolean;
  action_type: string;
  source_id: string;
  known?: { defender: boolean; shot_clock: boolean };
}

export interface StreamPayload {
  status?: string;
  mode?: string;
  event?: GameEvent;
  actual?: ActualShot | null;
  preview?: Preview;
  decision?: Decision | string;
  critique?: Critique | string;
  evidence?: Evidence[];
  stats?: OptionStats[];
  objective?: string;
  basis?: string;
  error?: StreamError;
}
