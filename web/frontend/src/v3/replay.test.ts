import { describe, expect, it } from "vitest";
import { groupStandings, leaderOf, V3Frame, V3Player, V3Replay } from "./replay";
import { v3PageFromHash } from "./V3App";

function frame(t: number, over: Partial<V3Frame>): V3Frame {
  return { t, b: [null, null], L: [1, 1], a: 3, x: 0, e: [], fa: [], fr: [], ca: [], cr: [], ...over };
}

function replay(frames: V3Frame[]): V3Replay {
  return {
    schema: "v3-web-replay/1",
    field: "ladder",
    seed: 1,
    warmup_ticks: 100,
    temperature: 1,
    fps: 24,
    pos_scale: 10,
    arena_radius: 600,
    cell_size: 1,
    half_grid: 600,
    grid_w: 1200,
    radius: { base: 1, scale: 1, length_scale: 10, max: 5 },
    groups: [
      { id: "r3dqs", label: "r3dqs", checkpoint: "x:u1", kind: "neural", rank: 3 },
      { id: "cut_off", label: "bot", checkpoint: null, kind: "scripted", rank: 4 },
    ],
    seats: ["r3dqs", "cut_off"],
    kills0: [2, 0],
    deaths0: [0, 1],
    ticks: frames.length,
    frames,
  };
}

const FRAMES = [
  frame(0, { b: [[1, 2, 0, 0, 10, 0], [1, 1, 50, 50]], L: [10, 4], fa: [5, 6] }),
  frame(1, { b: [[0, 2, 20, 0], null], L: [11, 4], fr: [5] }),
  frame(2, { b: [[0, 3, 30, 0], null], L: [12, 0], a: 1, e: [[0, 1]] }),
  frame(3, { b: [null, [1, 1, 70, 70]], L: [12, 3], a: 3 }),
];

describe("V3Player", () => {
  it("appends, trims and resets bodies", () => {
    const p = new V3Player(replay(FRAMES));
    expect(p.state.bodies).toEqual([[0, 0, 10, 0], [50, 50]]);
    p.seek(1);
    expect(p.state.bodies[0]).toEqual([10, 0, 20, 0]);
    expect([...p.state.food]).toEqual([6]);
    p.seek(2);
    expect(p.state.bodies).toEqual([[10, 0, 20, 0, 30, 0], []]);
    expect(p.state.kills).toEqual([3, 0]);
    expect(p.state.deaths).toEqual([0, 2]);
    p.seek(3);
    expect(p.state.bodies[1]).toEqual([70, 70]);
    expect(leaderOf(p.state)).toBe(0);
  });

  it("seeks backwards to the same state", () => {
    const p = new V3Player(replay(FRAMES));
    const fwd = JSON.stringify(p.seek(1).bodies);
    p.seek(3);
    expect(JSON.stringify(p.seek(1).bodies)).toBe(fwd);
    expect(p.state.kills).toEqual([2, 0]);
  });

  it("reports mass share per checkpoint", () => {
    const p = new V3Player(replay(FRAMES));
    const s = groupStandings(p.replay, p.seek(0));
    expect(s[0].group.id).toBe("r3dqs");
    expect(s[0].share).toBeCloseTo((100 * 10) / 14);
  });
});

describe("v3PageFromHash", () => {
  it("routes only the v3 hashes", () => {
    expect(v3PageFromHash("#v3")).toBe("watch");
    expect(v3PageFromHash("#v3-ladder")).toBe("ladder");
    expect(v3PageFromHash("#controls")).toBeNull();
    expect(v3PageFromHash("")).toBeNull();
  });
});
