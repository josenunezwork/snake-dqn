"""Review fix S1: the per-move 'length-aware separates the moves' count restricted to the 3
normal-speed moves (the S feature encodes only these). The 6-action version in
la_window_analyze.py counted immediately-fatal boost variants (count -1) as 'closed'."""
import json, sys
sys.path.insert(0, ".")
import la_window_probe as probe  # noqa: E402

for arm in ("frp3", "champion"):
    res = json.load(open(f"{arm}.json"))
    la = n = boost_only = 0
    for r in res:
        R = r["rows"]
        snaps = probe.unpack(r["file"])
        op = [any(c is not None and c >= row["L"] for c in row["counts"]) for row in R]
        if not any(op):
            continue
        ts = max(i for i, v in enumerate(op) if v)
        n += 1
        v2, m = snaps[ts]["v2_counts"], snaps[ts]["mask"]
        legal = [d for d in range(3) if m[d] or m[d + 3]]
        blind = all(int(v2[d]) >= 160 for d in legal)
        norm = [c for c in R[ts]["counts"][:3] if c is not None]
        if blind and norm and max(norm) >= R[ts]["L"] and min(norm) < R[ts]["L"]:
            la += 1
        if not any(c is not None and c >= R[ts]["L"] for c in R[ts]["counts"][:3]):
            boost_only += 1
    print(arm, "with open moment", n, "| blind and normal-speed length-aware counts separate", la,
          "| only a boost move open", boost_only)
