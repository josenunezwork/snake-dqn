import { useEffect, useRef } from "react";
import { darken } from "./colors";
import { bodyRadius, V3Replay, V3State } from "./replay";

export type Camera = { kind: "arena" } | { kind: "leader" } | { kind: "seat"; seat: number };

interface Props {
  replay: V3Replay;
  state: V3State;
  colors: string[];
  camera: Camera;
  followSeat: number; // resolved seat for leader/seat cameras, -1 if none
  viewWidth: number; // world units across the canvas when following
  labels: string[] | null; // per-seat text drawn by the head, or null
  onPick?: (seat: number) => void;
}

const BG = "#0d1117";
const ARENA = "#161b22";
const RIM = "#30363d";
const FOOD = "#58a6ff";
const CORPSE = "#ffc400";

/** Canvas renderer for one game-v3 world (circular arena, snakes, food). */
export default function V3Canvas({
  replay,
  state,
  colors,
  camera,
  followSeat,
  viewWidth,
  labels,
  onPick,
}: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  const centre = useRef<[number, number] | null>(null);
  const xform = useRef({ cx: 0, cy: 0, scale: 1, w: 0, h: 0 });

  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const dpr = window.devicePixelRatio || 1;
    const w = cv.clientWidth;
    const h = cv.clientHeight;
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
      cv.width = Math.round(w * dpr);
      cv.height = Math.round(h * dpr);
    }
    const ctx = cv.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const ps = replay.pos_scale;
    const R = replay.arena_radius;

    let cx = 0;
    let cy = 0;
    let span = 2 * R + 30;
    if (camera.kind !== "arena" && followSeat >= 0 && state.bodies[followSeat]?.length) {
      const b = state.bodies[followSeat];
      const hx = b[b.length - 2] / ps;
      const hy = b[b.length - 1] / ps;
      const prev = centre.current;
      // Ease the camera so it does not jitter with each body step.
      centre.current = prev ? [prev[0] * 0.85 + hx * 0.15, prev[1] * 0.85 + hy * 0.15] : [hx, hy];
      if (Math.hypot(centre.current[0] - hx, centre.current[1] - hy) > viewWidth)
        centre.current = [hx, hy];
      [cx, cy] = centre.current;
      span = viewWidth;
    } else {
      centre.current = null;
    }
    const scale = Math.min(w, h) / span;
    xform.current = { cx, cy, scale, w, h };
    const px = (x: number) => (x - cx) * scale + w / 2;
    const py = (y: number) => (y - cy) * scale + h / 2;

    ctx.fillStyle = BG;
    ctx.fillRect(0, 0, w, h);
    ctx.beginPath();
    ctx.arc(px(0), py(0), R * scale, 0, Math.PI * 2);
    ctx.fillStyle = ARENA;
    ctx.fill();
    ctx.lineWidth = 3;
    ctx.strokeStyle = RIM;
    ctx.stroke();

    // Food on the 1x grid: ambient pellets and corpse mass.
    const fr = Math.max(0.8, 0.45 * scale);
    const gw = replay.grid_w;
    const hg = replay.half_grid;
    const cs = replay.cell_size;
    const drawCells = (cells: Set<number>, col: string) => {
      ctx.fillStyle = col;
      ctx.beginPath();
      for (const c of cells) {
        const x = px(((c % gw) - hg + 0.5) * cs);
        const y = py((Math.floor(c / gw) - hg + 0.5) * cs);
        if (x < -4 || y < -4 || x > w + 4 || y > h + 4) continue;
        ctx.moveTo(x + fr, y);
        ctx.arc(x, y, fr, 0, Math.PI * 2);
      }
      ctx.fill();
    };
    drawCells(state.food, FOOD);
    drawCells(state.corpse, CORPSE);

    // Snakes, shortest first so the big ones sit on top.
    const order = state.length
      .map((len, i) => [len, i])
      .filter(([, i]) => state.alive[i] && state.bodies[i].length >= 2)
      .sort((a, b) => a[0] - b[0])
      .map(([, i]) => i);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    for (const i of order) {
      const b = state.bodies[i];
      const r = bodyRadius(replay, state.length[i]) * scale;
      const trace = () => {
        ctx.beginPath();
        ctx.moveTo(px(b[0] / ps), py(b[1] / ps));
        for (let k = 2; k < b.length; k += 2) ctx.lineTo(px(b[k] / ps), py(b[k + 1] / ps));
        if (b.length === 2) ctx.lineTo(px(b[0] / ps) + 0.01, py(b[1] / ps));
      };
      trace();
      ctx.strokeStyle = darken(colors[i]);
      ctx.lineWidth = 2 * r + 2;
      ctx.stroke();
      trace();
      ctx.strokeStyle = colors[i];
      ctx.lineWidth = 2 * r;
      ctx.stroke();
      const hx = px(b[b.length - 2] / ps);
      const hy = py(b[b.length - 1] / ps);
      ctx.beginPath();
      ctx.arc(hx, hy, Math.max(1.5, r * 1.15), 0, Math.PI * 2);
      ctx.fillStyle = colors[i];
      ctx.fill();
      const followed = camera.kind !== "arena" && i === followSeat;
      if (followed || state.boosting[i]) {
        ctx.lineWidth = followed ? 2 : 1;
        ctx.strokeStyle = "#ffffff";
        ctx.beginPath();
        ctx.arc(hx, hy, Math.max(3, r * (state.boosting[i] ? 1.8 : 1.4)), 0, Math.PI * 2);
        ctx.stroke();
      }
      if (labels) {
        ctx.font = "11px system-ui, sans-serif";
        ctx.textAlign = "center";
        ctx.fillStyle = "rgba(230,237,246,0.92)";
        ctx.fillText(labels[i], hx, hy - Math.max(6, r * 1.6) - 3);
      }
    }
  }, [replay, state, state.frame, colors, camera, followSeat, viewWidth, labels]);

  const pick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!onPick || !ref.current) return;
    const rect = ref.current.getBoundingClientRect();
    const { cx, cy, scale, w, h } = xform.current;
    const wx = (e.clientX - rect.left - w / 2) / scale + cx;
    const wy = (e.clientY - rect.top - h / 2) / scale + cy;
    const ps = replay.pos_scale;
    let best = -1;
    let bestD = Infinity;
    state.bodies.forEach((b, i) => {
      if (!state.alive[i] || b.length < 2) return;
      for (let k = 0; k < b.length; k += 8) {
        const d = Math.hypot(b[k] / ps - wx, b[k + 1] / ps - wy);
        if (d < bestD) {
          bestD = d;
          best = i;
        }
      }
    });
    if (best >= 0 && bestD * scale < 30) onPick(best);
  };

  return (
    <canvas
      ref={ref}
      className="v3-canvas"
      onClick={pick}
      aria-label="Game v3 arena"
      data-testid="v3-canvas"
    />
  );
}
