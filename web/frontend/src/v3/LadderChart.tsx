import { GROUP_COLORS } from "./colors";

export interface LadderStep {
  to: string;
  vs: string;
  delta: number;
  lo: number;
  hi: number;
  unit?: string;
  test: string;
  shares: [number, number];
}

export interface LadderData {
  rungs: { key: string; label: string; run: string }[];
  steps: LadderStep[];
  note: string;
  source: string;
}

interface StepBand {
  unit: string;
  top: number;
  gridTop: number;
  gridBottom: number;
  tickY: number;
  xmax: number;
  ticks: number[];
  fmtTick: (t: number) => string;
  decimals: number;
  items: { step: LadderStep; index: number }[];
}

function axisScale(maxHi: number): {
  xmax: number;
  ticks: number[];
  fmtTick: (t: number) => string;
} {
  if (maxHi >= 1) {
    const xmax = Math.ceil(maxHi + 0.5);
    return {
      xmax,
      ticks: Array.from({ length: xmax + 1 }, (_, i) => i),
      fmtTick: (t) => `+${t}`,
    };
  }
  const step = maxHi <= 0.15 ? 0.05 : maxHi <= 0.5 ? 0.1 : 0.2;
  const decimals = step < 0.1 ? 2 : 1;
  const count = Math.max(1, Math.ceil((maxHi + step * 0.3) / step));
  const xmax = Number((count * step).toFixed(decimals));
  return {
    xmax,
    ticks: Array.from({ length: count + 1 }, (_, i) => Number((i * step).toFixed(decimals))),
    fmtTick: (t) => (t === 0 ? "+0" : `+${t.toFixed(decimals)}`),
  };
}

/** Paired gain of each ladder rung over its reference, grouped onto honest unit axes. */
export default function LadderChart({ data }: { data: LadderData }) {
  const label = (k: string) => data.rungs.find((r) => r.key === k)?.label ?? k;
  const W = 360;
  const rowH = 46;
  const left = 112;
  const right = 18;

  const rawBands: { unit: string; items: { step: LadderStep; index: number }[] }[] = [];
  data.steps.forEach((step, index) => {
    const unit = step.unit ?? "pp";
    const prev = rawBands[rawBands.length - 1];
    if (prev && prev.unit === unit) {
      prev.items.push({ step, index });
    } else {
      rawBands.push({ unit, items: [{ step, index }] });
    }
  });

  let cursor = 8;
  const bands: StepBand[] = rawBands.map((b, bIdx) => {
    if (bIdx > 0) cursor += 14;
    const top = cursor;
    const gridTop = top - 4;
    const gridBottom = top + rowH * b.items.length + 4;
    const tickY = gridBottom + 14;
    cursor = tickY + 8;
    const maxHi = Math.max(...b.items.map(({ step }) => step.hi));
    const scale = axisScale(maxHi);
    const decimals = b.unit === "pp" ? 2 : 3;
    return {
      unit: b.unit,
      top,
      gridTop,
      gridBottom,
      tickY,
      ...scale,
      decimals,
      items: b.items,
    };
  });
  const H = Math.max(34, cursor);

  return (
    <figure className="v3-ladder-chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Ladder results chart">
        {bands.map((band, bIdx) => {
          const x = (v: number) => left + (v / band.xmax) * (W - left - right);
          return (
            <g key={`${band.unit}-${bIdx}`}>
              <text x={left - 12} y={band.tickY} fill="#9c9c9c" fontSize="9" textAnchor="end">
                gain ({band.unit})
              </text>
              {band.ticks.map((t) => (
                <g key={t}>
                  <line
                    x1={x(t)}
                    x2={x(t)}
                    y1={band.gridTop}
                    y2={band.gridBottom}
                    stroke="#2a2f36"
                  />
                  <text
                    x={x(t)}
                    y={band.tickY}
                    fill="#9c9c9c"
                    fontSize="10"
                    textAnchor="middle"
                  >
                    {band.fmtTick(t)}
                  </text>
                </g>
              ))}
              {band.items.map(({ step: s, index }, k) => {
                const y = band.top + rowH * k + rowH / 2 - 6;
                const best = index === data.steps.length - 1;
                const col = (best ? GROUP_COLORS[s.to] : undefined) ?? "#6b6b6b";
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
                    <circle
                      cx={x(s.delta)}
                      cy={y}
                      r={6}
                      fill={col}
                      stroke="#0d1117"
                      strokeWidth={2}
                    />
                    <text
                      x={x(s.delta)}
                      y={y - 10}
                      fill="#efefef"
                      fontSize="10"
                      textAnchor="middle"
                    >
                      +{s.delta.toFixed(band.decimals)} {band.unit}
                    </text>
                    <text x={x(0) + 2} y={y + 18} fill="#9c9c9c" fontSize="8.5">
                      <title>{s.test}</title>
                      {s.test.split(",")[0]}
                    </text>
                  </g>
                );
              })}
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
