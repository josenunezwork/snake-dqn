// Group colours follow the README chart palette (tools/media/make_charts.py, dark
// theme): the featured best policy is blue, older rungs get distinct hues, scripted bots grey.
export const GROUP_COLORS: Record<string, string> = {
  mfx2a: "#338ced",
  mdp1b: "#f472b6",
  r3dqs: "#e76624",
  run3: "#a78bfa",
  g1: "#34d399",
  plateau: "#f2c14e",
  cut_off: "#9c9c9c",
  head_evader: "#6b6b6b",
};

export const SHORT_LABELS: Record<string, string> = {
  mfx2a: "mfx2a",
  mdp1b: "mdp1b",
  r3dqs: "r3dqs",
  run3: "run 3",
  g1: "g1",
  plateau: "plateau",
  cut_off: "bot·cut",
  head_evader: "bot·evade",
};

function hslHex(h: number, s: number, l: number): string {
  const a = s * Math.min(l, 1 - l);
  const f = (n: number) => {
    const k = (n + h * 12) % 12;
    const c = l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1));
    return Math.round(255 * c)
      .toString(16)
      .padStart(2, "0");
  };
  return `#${f(0)}${f(8)}${f(4)}`;
}

/** One colour per seat: group colour in mixed fields, a golden-ratio hue in self-play. */
export function seatColors(seats: string[]): string[] {
  const mixed = new Set(seats).size > 1;
  return seats.map((g, i) =>
    mixed ? GROUP_COLORS[g] ?? "#cccccc" : hslHex((i * 0.61803398875) % 1, 0.75, 0.62),
  );
}

export function darken(hex: string, k = 0.55): string {
  const n = parseInt(hex.slice(1), 16);
  const r = Math.round(((n >> 16) & 255) * k);
  const g = Math.round(((n >> 8) & 255) * k);
  const b = Math.round((n & 255) * k);
  return `rgb(${r},${g},${b})`;
}
