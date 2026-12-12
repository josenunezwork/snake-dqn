import { GROUP_COLORS } from "./colors";

export interface LadderStep {
  to: string;
  vs: string;
  delta: number;
  lo: number;
  hi: number;
  test: string;
  shares: [number, number];
}

export interface LadderData {
  rungs: { key: string; label: string; run: string }[];
  steps: LadderStep[];
  note: string;
  source: string;
}

/** Paired gain of each ladder rung over the one below it, with 95% ranges. */
export default function LadderChart({ data }: { data: LadderData }) {
  const label = (k: string) => data.rungs.find((r) => r.key === k)?.label ?? k;
  const W = 360;
  const rowH = 46;
  const left = 112;
  const right = 18;
  const top = 8;
  const H = top + rowH * data.steps.length + 26;
  const xmax = Math.ceil(Math.max(...data.steps.map((s) => s.hi)) + 0.5);
  const x = (v: number) => left + (v / xmax) * (W - left - right);
  const ticks = Array.from({ length: xmax + 1 }, (_, i) => i);
  return (
    <figure className="v3-ladder-chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Ladder results chart">
        {ticks.map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={top - 4} y2={H - 22} stroke="#2a2f36" />
            <text x={x(t)} y={H - 8} fill="#9c9c9c" fontSize="10" textAnchor="middle">
              +{t}
            </text>
          </g>
        ))}
        {data.steps.map((s, k) => {
          const y = top + rowH * k + rowH / 2 - 6;
          const best = k === data.steps.length - 1;
          const col = best ? GROUP_COLORS.r3dqs : "#6b6b6b";
          return (
            <g key={s.to}>
              <text x={left - 8} y={y + 4} fill="#efefef" fontSize="11" textAnchor="end">
                {label(s.to)}
              </text>
              <text x={left - 8} y={y + 16} fill="#9c9c9c" fontSize="9" textAnchor="end">
                vs {label(s.vs)}
              </text>
              <line
                x1={x(s.lo)}
                x2={x(s.hi)}
                y1={y}
                y2={y}
                stroke={col}
                strokeWidth={3}
                strokeLinecap="round"
              />
              <circle cx={x(s.delta)} cy={y} r={6} fill={col} stroke="#0d1117" strokeWidth={2} />
              <text x={x(s.delta)} y={y - 10} fill="#efefef" fontSize="10" textAnchor="middle">
                +{s.delta.toFixed(2)} pp
              </text>
              <text x={x(0) + 2} y={y + 18} fill="#9c9c9c" fontSize="8.5">
                <title>{s.test}</title>
                {s.test.split(",")[0]}
              </text>
            </g>
          );
        })}
      </svg>
      <figcaption>
        {data.note} Source: <code>{data.source}</code>.
      </figcaption>
    </figure>
  );
}
