// Decoder for game-v3 web replays (schema v3-web-replay/1, written by
// tools/media/record_v3_replay.py). Bodies are delta-encoded from the simulator's
// ring buffer; this mirrors decode_bodies() in that file, which the backend tests
// check against the simulator tick by tick.

export interface V3Group {
  id: string;
  label: string;
  checkpoint: string | null;
  kind: "neural" | "scripted";
  rank: number;
}

export interface V3Frame {
  t: number;
  b: (number[] | null)[];
  L: number[];
  a: number;
  x: number;
  e: [number, number][];
  fa: number[];
  fr: number[];
  ca: number[];
  cr: number[];
}

export interface V3Replay {
  schema: string;
  field: string;
  seed: number;
  warmup_ticks: number;
  temperature: number;
  fps: number;
  pos_scale: number;
  arena_radius: number;
  cell_size: number;
  half_grid: number;
  grid_w: number;
  radius: { base: number; scale: number; length_scale: number; max: number };
  groups: V3Group[];
  seats: string[];
  kills0: number[];
  deaths0: number[];
  ticks: number;
  frames: V3Frame[];
}

export interface V3ReplaySummary {
  id: string;
  field: string;
  seed: number;
  ticks: number;
  warmup_ticks: number;
  fps: number;
  groups: V3Group[];
  bytes: number;
}

export interface KillEvent {
  frame: number;
  killer: number; // -1 = wall or own body
  victim: number;
}

export interface V3State {
  frame: number; // index of the last applied frame, -1 before the first
  bodies: number[][]; // flat [x0, y0, x1, y1, ...], tail first, world units * pos_scale
  alive: boolean[];
  boosting: boolean[];
  length: number[];
  kills: number[];
  deaths: number[];
  food: Set<number>;
  corpse: Set<number>;
  events: KillEvent[]; // most recent last, capped
}

const EVENT_CAP = 8;
const SNAPSHOT_EVERY = 240;

function freshState(r: V3Replay): V3State {
  const n = r.seats.length;
  return {
    frame: -1,
    bodies: Array.from({ length: n }, () => []),
    alive: new Array(n).fill(false),
    boosting: new Array(n).fill(false),
    length: new Array(n).fill(0),
    kills: [...r.kills0],
    deaths: [...r.deaths0],
    food: new Set(),
    corpse: new Set(),
    events: [],
  };
}

function cloneState(s: V3State): V3State {
  return {
    ...s,
    bodies: s.bodies.map((b) => b.slice()),
    alive: s.alive.slice(),
    boosting: s.boosting.slice(),
    length: s.length.slice(),
    kills: s.kills.slice(),
    deaths: s.deaths.slice(),
    food: new Set(s.food),
    corpse: new Set(s.corpse),
    events: s.events.slice(),
  };
}

/** Apply one frame in place. */
export function applyFrame(s: V3State, f: V3Frame, index: number): void {
  const n = s.bodies.length;
  for (let i = 0; i < n; i++) {
    const alive = Math.floor(f.a / 2 ** i) % 2 === 1;
    s.alive[i] = alive;
    s.boosting[i] = Math.floor(f.x / 2 ** i) % 2 === 1;
    s.length[i] = f.L[i];
    if (!alive) {
      s.bodies[i] = [];
      continue;
    }
    const ent = f.b[i];
    if (!ent) continue;
    const reset = ent[0] === 1;
    const keep = 2 * ent[1];
    let body = reset ? ent.slice(2) : s.bodies[i];
    if (!reset) for (let k = 2; k < ent.length; k++) body.push(ent[k]);
    if (keep <= 0) body = [];
    else if (body.length > keep) body = body.slice(body.length - keep);
    s.bodies[i] = body;
  }
  for (const c of f.fa) s.food.add(c);
  for (const c of f.fr) s.food.delete(c);
  for (const c of f.ca) s.corpse.add(c);
  for (const c of f.cr) s.corpse.delete(c);
  for (const [killer, victim] of f.e) {
    s.deaths[victim] += 1;
    if (killer >= 0) s.kills[killer] += 1;
    s.events.push({ frame: index, killer, victim });
  }
  if (s.events.length > EVENT_CAP) s.events.splice(0, s.events.length - EVENT_CAP);
  s.frame = index;
}

/** Sequential player with periodic snapshots so seeking stays cheap. */
export class V3Player {
  readonly replay: V3Replay;
  state: V3State;
  private snapshots = new Map<number, V3State>();

  constructor(replay: V3Replay) {
    this.replay = replay;
    this.state = freshState(replay);
    this.seek(0);
  }

  get frames(): number {
    return this.replay.frames.length;
  }

  /** Move to frame ``target`` (clamped); returns the new state. */
  seek(target: number): V3State {
    const last = this.frames - 1;
    const want = Math.max(0, Math.min(last, Math.floor(target)));
    if (want < this.state.frame) {
      const key = Math.floor(want / SNAPSHOT_EVERY) * SNAPSHOT_EVERY;
      const snap = this.snapshots.get(key);
      this.state = snap && snap.frame <= want ? cloneState(snap) : freshState(this.replay);
    }
    while (this.state.frame < want) {
      const i = this.state.frame + 1;
      applyFrame(this.state, this.replay.frames[i], i);
      if (i % SNAPSHOT_EVERY === 0 && !this.snapshots.has(i))
        this.snapshots.set(i, cloneState(this.state));
    }
    return this.state;
  }
}

export function bodyRadius(r: V3Replay, length: number): number {
  const w = r.radius.base + r.radius.scale * Math.log2(1 + length / r.radius.length_scale);
  return Math.min(r.radius.max, w);
}

export function leaderOf(s: V3State): number {
  let best = -1;
  for (let i = 0; i < s.length.length; i++)
    if (s.alive[i] && (best < 0 || s.length[i] > s.length[best])) best = i;
  return best;
}

export interface GroupStanding {
  group: V3Group;
  seats: number;
  mass: number;
  share: number; // % of total live mass
  kills: number;
  deaths: number;
}

export function groupStandings(r: V3Replay, s: V3State): GroupStanding[] {
  const total = s.length.reduce((acc, v, i) => acc + (s.alive[i] ? v : 0), 0) || 1;
  return r.groups
    .map((g) => {
      let seats = 0;
      let mass = 0;
      let kills = 0;
      let deaths = 0;
      r.seats.forEach((sg, i) => {
        if (sg !== g.id) return;
        seats += 1;
        if (s.alive[i]) mass += s.length[i];
        kills += s.kills[i];
        deaths += s.deaths[i];
      });
      return { group: g, seats, mass, share: (100 * mass) / total, kills, deaths };
    })
    .sort((a, b) => b.share / Math.max(1, b.seats) - a.share / Math.max(1, a.seats));
}
