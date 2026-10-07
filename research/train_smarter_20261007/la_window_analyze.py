import json, sys
import numpy as np
sys.path.insert(0, '.')
import la_window_probe as probe

def analyze(arm):
    res = json.load(open(f"{arm}.json"))
    out = dict(n=len(res), closed_at_start=0, never_open=0, pnr_frames=[], own_entry=0, later_close=0,
               blind_at_pnr=0, la_info_at_pnr=0, ratio_start=[], L=[], ratio_start_taken=[],
               own_entry_capped_also_saw=0, open_frac_window=[], L_closed_start=[], L_open_start=[])
    for r in res:
        rows = r["rows"]
        snaps = probe.unpack(r["file"])
        L0 = rows[0]["L"]; out["L"].append(rows[-1]["L"])
        def opens(row):
            L = row["L"]
            return {a: (c is not None and c >= L) for a, c in enumerate(row["counts"]) if c is not None}
        op = [opens(row) for row in rows]
        any_open = [any(o.values()) for o in op]
        out["open_frac_window"].append(float(np.mean(any_open)))
        best0 = max(c for c in rows[0]["counts"] if c is not None)
        out["ratio_start"].append(best0 / rows[0]["L"])
        tk = rows[0]["counts"][rows[0]["final"]]
        out["ratio_start_taken"].append((tk if tk is not None else -1) / rows[0]["L"])
        if not any_open[0]:
            out["closed_at_start"] += 1; out["L_closed_start"].append(rows[0]["L"])
        else:
            out["L_open_start"].append(rows[0]["L"])
        if not any(any_open):
            out["never_open"] += 1
            continue
        ts = max(i for i, v in enumerate(any_open) if v)
        out["pnr_frames"].append(len(rows) - 1 - ts)
        taken_open = op[ts].get(rows[ts]["final"], False)
        v2 = snaps[ts]["v2_counts"]
        capped_all_full = all(int(x) >= 160 for x, m in zip(v2, [snaps[ts]["mask"][d] or snaps[ts]["mask"][d+3] for d in range(3)]) if m)
        la_vals = [c for c in rows[ts]["counts"] if c is not None]
        la_differs = (max(la_vals) >= rows[ts]["L"]) and (min(la_vals) < rows[ts]["L"])
        if capped_all_full: out["blind_at_pnr"] += 1
        if capped_all_full and la_differs: out["la_info_at_pnr"] += 1
        if taken_open: out["later_close"] += 1
        else:
            out["own_entry"] += 1
            # did the capped view distinguish the taken (closing) move from the open one?
            d_taken = rows[ts]["final"] % 3
            open_dirs = {a % 3 for a, v in op[ts].items() if v}
            if int(v2[d_taken]) < max(int(v2[d]) for d in open_dirs): out["own_entry_capped_also_saw"] += 1
    return out

for arm in ("frp3", "champion"):
    o = analyze(arm)
    pf = np.array(o["pnr_frames"])
    print(f"== {arm}: self-death windows {o['n']}")
    print(f" length-aware CLOSED already 120 decisions before death (all legal moves -> region < L): {o['closed_at_start']}")
    print(f" never open in window: {o['never_open']}")
    print(f" with a length-aware open moment in window: {len(pf)}; frames before death median {np.median(pf) if len(pf) else None}, IQR {np.percentile(pf,[25,75]) if len(pf) else None}")
    print(f"   at last open moment: hero's own move closed it (alt open): {o['own_entry']} (capped view also ranked it lower: {o['own_entry_capped_also_saw']}); hero move open, closed later: {o['later_close']}")
    print(f"   capped(160) counts all full at last open moment: {o['blind_at_pnr']}; of those length-aware distinguished moves: {o['la_info_at_pnr']}")
    rs = np.array(o["ratio_start"])
    print(f" best-move region/L at window start: median {np.median(rs):.2f}, q25 {np.percentile(rs,25):.2f}, q75 {np.percentile(rs,75):.2f}; frac <0.5: {np.mean(rs<0.5):.2f}, frac <0.9: {np.mean(rs<0.9):.2f}")
    print(f" L at death median {np.median(o['L'])}; L at start closed median {np.median(o['L_closed_start']) if o['L_closed_start'] else None}, open median {np.median(o['L_open_start']) if o['L_open_start'] else None}")
    print(f" mean fraction of window decisions with some length-aware open move: {np.mean(o['open_frac_window']):.2f}")
