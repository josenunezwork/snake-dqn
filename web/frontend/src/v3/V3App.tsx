import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import LadderChart, { LadderData } from "./LadderChart";
import { GROUP_COLORS, SHORT_LABELS, seatColors } from "./colors";
import { groupStandings, leaderOf, V3Player, V3Replay, V3ReplaySummary } from "./replay";
import V3Canvas, { Camera } from "./V3Canvas";
import "./v3.css";

export type V3Page = "watch" | "ladder";

const PAGES: { id: V3Page; hash: string; label: string; field: string }[] = [
  { id: "watch", hash: "#v3", label: "Watch v3", field: "selfplay" },
  { id: "ladder", hash: "#v3-ladder", label: "Watch the ladder", field: "ladder" },
];

export function v3PageFromHash(hash: string): V3Page | null {
  if (hash === "#v3-ladder") return "ladder";
  if (hash === "#v3" || hash.startsWith("#v3/")) return "watch";
  return null;
}

const SPEEDS = [0.5, 1, 2, 4, 8];

/** Game-v3 pages: self-play viewer and the ladder field, both from precomputed replays. */
export default function V3App({ page }: { page: V3Page }) {
  const field = PAGES.find((p) => p.id === page)!.field;
  const [bank, setBank] = useState<V3ReplaySummary[] | null>(null);
  const [bankError, setBankError] = useState<string | null>(null);
  const [replayId, setReplayId] = useState<string | null>(null);
  const [player, setPlayer] = useState<V3Player | null>(null);
  const [loading, setLoading] = useState(false);
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(1);
  const [camera, setCamera] = useState<Camera>({ kind: "arena" });
  const [viewWidth, setViewWidth] = useState(220);
  const [ladder, setLadder] = useState<LadderData | null>(null);

  useEffect(() => {
    fetch("/api/v3/replays")
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then((d) => setBank(d.replays as V3ReplaySummary[]))
      .catch((e) => setBankError(String(e.message ?? e)));
    fetch("/api/v3/ladder")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => d && setLadder(d as LadderData))
      .catch(() => setLadder(null));
  }, []);

  const choices = useMemo(() => (bank ?? []).filter((r) => r.field === field), [bank, field]);

  useEffect(() => {
    if (choices.length && !choices.some((c) => c.id === replayId)) setReplayId(choices[0].id);
  }, [choices, replayId]);

  useEffect(() => {
    if (!replayId) return;
    let cancelled = false;
    setLoading(true);
    fetch(`/api/v3/replays/${encodeURIComponent(replayId)}`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then((doc: V3Replay) => {
        if (cancelled) return;
        setPlayer(new V3Player(doc));
        setFrame(0);
        setCamera({ kind: "arena" });
      })
      .catch((e) => !cancelled && setBankError(String(e.message ?? e)))
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
  }, [replayId]);

  // Playback clock: advance whole frames at fps x speed, loop at the end.
  useEffect(() => {
    const prev = document.title;
    document.title = `snake-dqn · game v3 · ${PAGES.find((p) => p.id === page)!.label}`;
    return () => {
      document.title = prev;
    };
  }, [page]);

  const acc = useRef(0);
  useEffect(() => {
    if (!player || !playing) return;
    let raf = 0;
    let last = performance.now();
    const tick = (now: number) => {
      acc.current += ((now - last) / 1000) * player.replay.fps * speed;
      last = now;
      const steps = Math.floor(acc.current);
      if (steps > 0) {
        acc.current -= steps;
        setFrame((f) => {
          const next = f + steps;
          return next >= player.frames ? 0 : next;
        });
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [player, playing, speed]);

  const state = useMemo(() => (player ? player.seek(frame) : null), [player, frame]);
  const replay = player?.replay ?? null;
  const colors = useMemo(() => (replay ? seatColors(replay.seats) : []), [replay]);
  const labels = useMemo(
    () =>
      replay && field === "ladder"
        ? replay.seats.map((g) => SHORT_LABELS[g] ?? g)
        : replay
          ? replay.seats.map((_, i) => `#${i}`)
          : null,
    [replay, field],
  );
  const leader = state ? leaderOf(state) : -1;
  const followSeat =
    camera.kind === "leader" ? leader : camera.kind === "seat" ? camera.seat : -1;
  const groupLabel = useCallback(
    (seat: number) => {
      if (!replay) return "";
      const g = replay.groups.find((x) => x.id === replay.seats[seat]);
      return g ? (g.checkpoint ? `${g.label} · ${g.checkpoint}` : g.label) : replay.seats[seat];
    },
    [replay],
  );

  const seatRows = state
    ? state.length
        .map((len, i) => ({ i, len, alive: state.alive[i] }))
        .sort((a, b) => Number(b.alive) - Number(a.alive) || b.len - a.len)
    : [];
  const standings = replay && state && field === "ladder" ? groupStandings(replay, state) : [];
  const totalMass = state ? state.length.reduce((a, v, i) => a + (state.alive[i] ? v : 0), 0) : 0;
  const tickNo = replay && state ? replay.warmup_ticks + state.frame : 0;

  return (
    <div className="v3-app">
      <div className="topbar">
        <h1>
          snake-dqn <span className="dim">· game v3</span>
        </h1>
        <nav className="v3-nav" aria-label="Game v3 pages">
          {PAGES.map((p) => (
            <a key={p.id} href={p.hash} className={"pill pill-btn" + (p.id === page ? " on" : "")}>
              {p.label}
            </a>
          ))}
          <a href="#controls" className="pill pill-btn">
            ← grid game
          </a>
        </nav>
        <div className="spacer" />
        <span
          className="pill"
          title="Live inference of the featured M net mfx2a takes ~139 ms per 24-snake tick on one Mac CPU thread (r3dqs ~47 ms), over the 41.67 ms budget at 24 fps, so these pages play precomputed CPU rollouts."
        >
          precomputed rollout · 24 snakes · r=600 arena
        </span>
      </div>

      <div className="v3-main">
        <div className="v3-stage">
          {replay && state ? (
            <V3Canvas
              replay={replay}
              state={state}
              colors={colors}
              camera={camera}
              followSeat={followSeat}
              viewWidth={viewWidth}
              labels={labels}
              onPick={(seat) => setCamera({ kind: "seat", seat })}
            />
          ) : (
            <div className="v3-empty">
              {bankError
                ? `Could not load v3 replays: ${bankError}`
                : bank && !choices.length
                  ? "No v3 replays in the bank. Record some with tools/media/record_v3_replay.py and set SNAKE_V3_REPLAY_DIR."
                  : loading
                    ? "Loading replay…"
                    : "Loading…"}
            </div>
          )}
          {replay && state && (
            <div className="v3-controls">
              <button className="pill pill-btn" onClick={() => setPlaying((p) => !p)}>
                {playing ? "❚❚ pause" : "▶ play"}
              </button>
              <input
                type="range"
                min={0}
                max={player!.frames - 1}
                value={frame}
                onChange={(e) => setFrame(Number(e.target.value))}
                aria-label="Replay position"
              />
              <span className="pill mono">
                tick {tickNo.toLocaleString()} · {(state.frame / replay.fps).toFixed(0)}s /{" "}
                {(player!.frames / replay.fps).toFixed(0)}s
              </span>
              <select
                value={speed}
                onChange={(e) => setSpeed(Number(e.target.value))}
                aria-label="Playback speed"
              >
                {SPEEDS.map((s) => (
                  <option key={s} value={s}>
                    {s}×
                  </option>
                ))}
              </select>
              <select
                value={camera.kind === "seat" ? `seat:${camera.seat}` : camera.kind}
                onChange={(e) => {
                  const v = e.target.value;
                  setCamera(
                    v.startsWith("seat:")
                      ? { kind: "seat", seat: Number(v.slice(5)) }
                      : { kind: v as "arena" | "leader" },
                  );
                }}
                aria-label="Camera"
              >
                <option value="arena">camera: whole arena</option>
                <option value="leader">camera: follow leader</option>
                {replay.seats.map((_, i) => (
                  <option key={i} value={`seat:${i}`}>
                    camera: follow #{i} ({SHORT_LABELS[replay.seats[i]] ?? replay.seats[i]})
                  </option>
                ))}
              </select>
              {camera.kind !== "arena" && (
                <label className="v3-zoom">
                  zoom
                  <input
                    type="range"
                    min={80}
                    max={700}
                    step={10}
                    value={760 - viewWidth}
                    onChange={(e) => setViewWidth(760 - Number(e.target.value))}
                    aria-label="Zoom"
                  />
                </label>
              )}
            </div>
          )}
        </div>

        <aside className="v3-side">
          <div className="v3-card">
            <div className="v3-row">
              <label>
                replay{" "}
                <select
                  value={replayId ?? ""}
                  onChange={(e) => setReplayId(e.target.value)}
                  aria-label="Replay"
                >
                  {choices.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.id} · {Math.round(c.ticks / c.fps)}s
                    </option>
                  ))}
                </select>
              </label>
            </div>
            {replay && (
              <p className="v3-dim">
                {field === "ladder"
                  ? "mfx2a, mdp1b and r3dqs in a field of older ladder checkpoints and scripted bots; every snake is labelled with its checkpoint."
                  : "24 copies of mfx2a, the best v3 checkpoint (a 4.9M-parameter M net trained from mdp1b in a mixed field of frozen S nets and scripted bots), in self-play."}{" "}
                Seed {replay.seed}, recorded after {replay.warmup_ticks.toLocaleString()} warm-up
                ticks, sampled at T={replay.temperature}.
              </p>
            )}
          </div>

          {state && leader >= 0 && (
            <div className="v3-card v3-leader" aria-label="Current leader">
              <span className="v3-swatch" style={{ background: colors[leader] }} />
              <div>
                <div className="v3-dim">leader</div>
                <strong>
                  #{leader} · {groupLabel(leader)}
                </strong>
                <div className="mono">
                  length {state.length[leader]} · kills {state.kills[leader]} · deaths{" "}
                  {state.deaths[leader]}
                </div>
              </div>
            </div>
          )}

          {standings.length > 0 && (
            <div className="v3-card">
              <h3>By checkpoint</h3>
              <table className="v3-table" aria-label="Standings by checkpoint">
                <thead>
                  <tr>
                    <th>checkpoint</th>
                    <th>seats</th>
                    <th title="mean length per seat">len</th>
                    <th title="share of the live mass in the world">mass</th>
                    <th>kills</th>
                    <th>deaths</th>
                  </tr>
                </thead>
                <tbody>
                  {standings.map((s) => (
                    <tr key={s.group.id}>
                      <td>
                        <span
                          className="v3-swatch sm"
                          style={{ background: GROUP_COLORS[s.group.id] }}
                        />
                        <span title={`${s.group.label} · ${s.group.checkpoint ?? "scripted bot"}`}>
                          {SHORT_LABELS[s.group.id] ?? s.group.label}
                        </span>
                      </td>
                      <td className="num">{s.seats}</td>
                      <td className="num">{Math.round(s.mass / Math.max(1, s.seats))}</td>
                      <td className="num">
                        <span className="v3-bar">
                          <span
                            style={{
                              width: `${Math.min(100, s.share)}%`,
                              background: GROUP_COLORS[s.group.id],
                            }}
                          />
                        </span>
                        {s.share.toFixed(1)}%
                      </td>
                      <td className="num">{s.kills}</td>
                      <td className="num">{s.deaths}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="v3-dim">
                Kills and deaths count the whole game, warm-up included. One replay is a
                visualisation, not an evaluation.
              </p>
            </div>
          )}

          {page === "ladder" && ladder && (
            <div className="v3-card">
              <h3>The v3 ladder</h3>
              <LadderChart data={ladder} />
            </div>
          )}

          {state && state.events.length > 0 && (
            <div className="v3-card">
              <h3>Recent deaths</h3>
              <ul className="v3-feed">
                {[...state.events].reverse().map((ev, k) => (
                  <li key={`${ev.frame}-${ev.victim}-${k}`}>
                    {ev.killer >= 0 ? (
                      <>
                        <b style={{ color: colors[ev.killer] }}>#{ev.killer}</b> killed{" "}
                      </>
                    ) : (
                      "wall or own body: "
                    )}
                    <b style={{ color: colors[ev.victim] }}>#{ev.victim}</b>
                    {field === "ladder" &&
                      ` (${SHORT_LABELS[replay!.seats[ev.killer]] ?? "—"} → ${
                        SHORT_LABELS[replay!.seats[ev.victim]]
                      })`}
                  </li>
                ))}
              </ul>
            </div>
          )}

          {state && replay && (
            <div className="v3-card">
              <h3>Snakes</h3>
              <table className="v3-table" aria-label="Snakes">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>checkpoint</th>
                    <th>length</th>
                    <th>mass</th>
                    <th>kills</th>
                    <th>deaths</th>
                  </tr>
                </thead>
                <tbody>
                  {seatRows.map(({ i, len, alive }) => (
                    <tr
                      key={i}
                      className={
                        (followSeat === i && camera.kind !== "arena" ? "sel " : "") +
                        (alive ? "" : "dead")
                      }
                      onClick={() => setCamera({ kind: "seat", seat: i })}
                      title="Follow this snake"
                    >
                      <td>
                        <span className="v3-swatch sm" style={{ background: colors[i] }} />
                        {i}
                      </td>
                      <td>{SHORT_LABELS[replay.seats[i]] ?? replay.seats[i]}</td>
                      <td className="num">{alive ? len : "—"}</td>
                      <td className="num">
                        {alive && totalMass ? `${((100 * len) / totalMass).toFixed(1)}%` : "—"}
                      </td>
                      <td className="num">{state.kills[i]}</td>
                      <td className="num">{state.deaths[i]}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          <p className="v3-dim v3-foot">
            Human play against v3 is not offered: live inference misses the 24 fps budget on
            one Mac CPU thread.
          </p>
        </aside>
      </div>
    </div>
  );
}
