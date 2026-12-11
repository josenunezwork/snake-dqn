"""Markdown summary rendering for ``arena_eval`` results (``summary.md``).

Re-exported by :mod:`research.v3_ppo.arena_eval`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def _format_measured_spread_bullet(pairs: Sequence[Mapping[str, Any]]) -> str | None:
    """Summarize actually measured per-world mass-share spread and 95% CI half-width."""
    if not pairs:
        return None
    sds = [float(pw.get("per_world_mass_share_std", 0.0)) for pw in pairs]
    hws = [
        float(
            pw.get(
                "mass_share_ci95_half_width",
                0.5 * (float(pw["mass_share_a_ci95"][1]) - float(pw["mass_share_a_ci95"][0])),
            )
        )
        for pw in pairs
    ]
    med_sd_pct = 100.0 * float(np.median(sds))
    max_sd_pct = 100.0 * float(np.max(sds))
    max_hw_pct = 100.0 * float(np.max(hws))
    max_gap_pp = 2.0 * max_hw_pct
    w_cnt = int(pairs[0].get("num_worlds", 0))
    sep_clause = (
        "separates a 5.00 pp (52.5% vs 47.5%) A-B mass-share gap at the measured spread"
        if max_gap_pp <= 5.0
        else (
            f"separates A-B mass-share gaps >= {max_gap_pp:.2f} pp "
            "(does not separate a 5.00 pp gap at this measured spread)"
        )
    )
    return (
        f"- **Measured World-to-World Spread (`{w_cnt}` worlds):** "
        f"per-world mass-share SD median `{med_sd_pct:.2f}%`, max `{max_sd_pct:.2f}%` -> "
        f"worst-case 95% CI half-width `±{max_hw_pct:.2f}%` on mass share "
        f"(`±{max_gap_pp:.2f} pp` on `A - B` gap; {sep_clause})"
    )


def format_eval_markdown(result: Mapping[str, Any]) -> str:
    """Format an ``arena_eval`` result dictionary into human-readable GitHub Markdown tables."""
    mode = str(result.get("mode", ""))
    if mode == "anchor":
        from research.v3_ppo.anchor_eval import format_anchor_markdown

        return format_anchor_markdown(result)
    if mode == "search-probe":
        from research.v3_ppo.search_probe import format_search_probe_markdown

        return format_search_probe_markdown(result)
    if mode == "intruder":
        from research.v3_ppo.intruder_eval import format_intruder_markdown

        return format_intruder_markdown(result)
    cfg = result.get("eval_config", {})
    tp = result.get("throughput", {})
    lines: list[str] = [
        f"# Game V3.1 Arena Evaluation (`{mode}`)",
        "",
        f"- **Commit:** `{result.get('code_commit')}` | **Seed:** `{result.get('seed')}` | "
        f"**Action mode:** `{'greedy' if result.get('greedy') else 'sampled'}` | "
        f"**Device:** `{cfg.get('device')}` | **Wall:** `{tp.get('wall_seconds')}s`",
    ]

    if mode == "head-to-head":
        lines.append(
            f"- **Horizon:** `{cfg.get('num_envs')}` worlds × "
            f"(`{cfg.get('burnin_ticks')}` burn-in + `{cfg.get('window_ticks')}` window ticks), "
            f"`{cfg.get('num_snakes')}` seats rotated via `(slot + world) % P`"
        )
        spread_line = _format_measured_spread_bullet(result.get("pairwise", []))
        if spread_line is not None:
            lines.append(spread_line)
        lines.extend(
            [
                "",
                "## Per-Policy Window Summary",
                "",
                "| Policy | Net | Acted Steps | Time-Avg Len | Arena Mass Share | Kills / 1k | "
                "Deaths / 1k | Boost % | Eaten / 1k | Shed / 1k |",
                "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for p in result["per_policy"]:
            lines.append(
                f"| `{p['label']}` | {p['net_size']} | {p['acted_steps']:,} | "
                f"{p['time_averaged_length']:.2f} | {100.0 * p['arena_mass_share']:.2f}% | "
                f"{p['kills_per_1k_agent_steps']:.3f} | {p['deaths_per_1k_agent_steps']:.3f} | "
                f"{100.0 * p['boost_share']:.2f}% | {p['mass_eaten_per_1k_agent_steps']:.2f} | "
                f"{p['mass_shed_boost_per_1k_agent_steps']:.2f} |"
            )

        lines.extend(
            [
                "",
                "## Pairwise Comparisons (Bootstrap 95% CI & Measured World Spread)",
                "",
                "| Matchup (A vs B) | Worlds | A Mass Share [95% CI] | World Spread SD | ±CI95 "
                "Half-Width | Mass Diff (A-B) [95% CI] | Kills (A on B / B on A) | Kill "
                "Balance/World [95% CI] |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for pw in result["pairwise"]:
            ci_s = pw["mass_share_a_ci95"]
            ci_d = pw["mass_share_diff_ci95"]
            ci_k = pw["kill_balance_per_world_ci95"]
            sd_pct = 100.0 * float(pw.get("per_world_mass_share_std", 0.0))
            hw_pct = 100.0 * float(
                pw.get("mass_share_ci95_half_width", 0.5 * (float(ci_s[1]) - float(ci_s[0])))
            )
            lines.append(
                f"| `{pw['pair']}` | {pw['num_worlds']} | "
                f"{100.0 * pw['mass_share_a']:.2f}% [{100.0 * ci_s[0]:.2f}%, "
                f"{100.0 * ci_s[1]:.2f}%] | "
                f"{sd_pct:.2f}% | ±{hw_pct:.2f}% | "
                f"{100.0 * pw['mass_share_diff_a_minus_b']:+.2f}% "
                f"[{100.0 * ci_d[0]:+.2f}%, {100.0 * ci_d[1]:+.2f}%] | "
                f"{pw['kills_a_on_b']} / {pw['kills_b_on_a']} ({pw['kill_balance_a_minus_b']:+d}) "
                "| "
                f"{pw['kill_balance_per_world']:+.2f} [{ci_k[0]:+.2f}, {ci_k[1]:+.2f}] |"
            )

        km = result["kill_matrix"]
        cols = km["columns"]
        lines.extend(
            [
                "",
                "## Kill Matrix (Rows = Victim, Columns = Killer / Cause)",
                "",
                "| Victim \\ Killer | " + " | ".join(f"`{c}`" for c in cols) + " | Total Deaths |",
                "| :--- | " + " | ".join("---:" for _ in cols) + " | ---: |",
            ]
        )
        for v_lbl, r_dict in km["victim_by_killer"].items():
            vals = " | ".join(str(r_dict[c]) for c in cols)
            lines.append(f"| `{v_lbl}` | {vals} | {r_dict['total_deaths']} |")

        p_labels = [p["label"] for p in result["per_policy"]]
        lines.extend(
            [
                "",
                "## Share of Total Arena Mass Over Time",
                "",
                "| Tick Window | Phase | "
                + " | ".join(f"`{lbl}` Share (Len)" for lbl in p_labels)
                + " |",
                "| :--- | :---: | " + " | ".join("---:" for _ in p_labels) + " |",
            ]
        )
        for row in result["mass_share_over_time"]:
            cells = " | ".join(
                f"{100.0 * row['mass_shares'][lbl]:.1f}% ({row['mean_lengths'][lbl]:.1f})"
                for lbl in p_labels
            )
            lines.append(
                f"| `[{row['tick_start']}, {row['tick_end']})` | {row['phase']} | {cells} |"
            )

    elif mode == "round-robin":
        exec_mode = (
            f"batched (`<= {cfg.get('pairs_per_batch')}` pairs/batch)"
            if cfg.get("batched_pairs", True)
            else "sequential (`1` pair/sim)"
        )
        lines.append(
            f"- **Tournament:** `{cfg.get('num_policies')}` policies (`{cfg.get('num_pairs')}` "
            f"pairs, {exec_mode}), "
            f"`{cfg.get('num_envs')}` worlds × (`{cfg.get('burnin_ticks')}` + "
            f"`{cfg.get('window_ticks')}` ticks)"
        )
        lines.append(f"- **Ranking & Ratings:** {result.get('rating_model')}")
        spread_line = _format_measured_spread_bullet(result.get("pairs", []))
        if spread_line is not None:
            lines.append(spread_line)
        lines.extend(
            [
                "",
                "## Round-Robin Standings (Ranked by Mean Pairwise Mass Share)",
                "",
                "| Rank | Policy | Net | Mean Mass Share [95% CI] | World Wins | BT Elo [95% CI] "
                "(Secondary) | Time-Avg Len | Kills / 1k | Deaths / 1k | Net Kills |",
                "| ---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for s in result["standings"]:
            eci = s["elo_ci95"]
            m_sh = float(s["mean_pairwise_mass_share"])
            m_ci = s.get("mean_pairwise_mass_share_ci95", [m_sh, m_sh])
            lines.append(
                f"| {s['rank']} | `{s['label']}` | {s['net_size']} | "
                f"{100.0 * m_sh:.2f}% [{100.0 * float(m_ci[0]):.2f}%, "
                f"{100.0 * float(m_ci[1]):.2f}%] | "
                f"{s['world_wins']:.1f}/{s['world_games']} ({100.0 * s['world_win_rate']:.1f}%) | "
                f"{s['elo']:.1f} [{eci[0]:.1f}, {eci[1]:.1f}] | "
                f"{s['time_averaged_length']:.2f} | {s['kills_per_1k_agent_steps']:.3f} | "
                f"{s['deaths_per_1k_agent_steps']:.3f} | {s['net_kill_balance']:+d} |"
            )

        if result.get("pairs"):
            lines.extend(
                [
                    "",
                    "## Pairwise Matchups (Bootstrap 95% CI & Measured World Spread)",
                    "",
                    "| Pair | Matchup (A vs B) | Worlds | A Mass Share [95% CI] | World Spread "
                    "SD | ±CI95 Half-Width | Mass Diff (A-B) [95% CI] | Kills (A on B / B on A) |",
                    "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for pw in result["pairs"]:
                ci_s = pw["mass_share_a_ci95"]
                ci_d = pw["mass_share_diff_ci95"]
                sd_pct = 100.0 * float(pw.get("per_world_mass_share_std", 0.0))
                hw_pct = 100.0 * float(
                    pw.get("mass_share_ci95_half_width", 0.5 * (float(ci_s[1]) - float(ci_s[0])))
                )
                lines.append(
                    f"| `{pw['unit_id']}` | `{pw['pair']}` | {pw['num_worlds']} | "
                    f"{100.0 * pw['mass_share_a']:.2f}% [{100.0 * ci_s[0]:.2f}%, "
                    f"{100.0 * ci_s[1]:.2f}%] | "
                    f"{sd_pct:.2f}% | ±{hw_pct:.2f}% | "
                    f"{100.0 * pw['mass_share_diff_a_minus_b']:+.2f}% "
                    f"[{100.0 * ci_d[0]:+.2f}%, {100.0 * ci_d[1]:+.2f}%] | "
                    f"{pw['kills_a_on_b']} / {pw['kills_b_on_a']} "
                    f"({pw['kill_balance_a_minus_b']:+d}) |"
                )

    elif mode == "long-game":
        pol0 = result["policies"][0]
        ws = result["window_summary"]
        opp_str = (
            "all 24 self-play seats"
            if cfg.get("opponent_policy") is None
            else f"{cfg.get('learner_slots')} seats vs {cfg.get('opponent_policy')}"
        )
        lines.append(
            f"- **Policy:** `{pol0['label']}` (`{pol0['net_size']}`, `{opp_str}`) | "
            f"**Horizon:** `{cfg.get('num_envs')}` worlds × "
            f"(`{cfg.get('burnin_ticks')}` burn-in + `{cfg.get('window_ticks')}` window ticks)"
        )
        lines.append(
            f"- **Post-Burn-in Headline:** Time-Avg Len `{ws['time_averaged_length']:.2f}`, "
            f"World Max Len `{ws['mean_world_max_length']:.1f}` (peak "
            f"`{ws['peak_world_max_length']}`), "
            f"Stuck (`age>500, |L-{cfg.get('start_length')}|<=2`) "
            f"`{100.0 * ws['stuck_share']:.2f}%` "
            f"(`{ws['stuck_snake_ticks']:,}/{ws['older_than_500_snake_ticks']:,}`)"
        )

        lines.extend(
            [
                "",
                "## Metrics Binned by World Age",
                "",
                "| World Age | Phase | Acted Steps | Deaths | Kills | Len | Max Snake "
                "(Mean/Peak) | Growth/1k | Deaths/1k | Kills/1k | Boost % | Eaten/Shed /1k | "
                "Turns (HL/SL/St/SR/HR %) | Stuck % |",
                "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
                "---: | ---: | ---: |",
            ]
        )
        for b in result["world_age_bins"]:
            ts = b["turn_level_shares"]
            turn_s = (
                f"{100*ts['hard_left']:.1f}/{100*ts['soft_left']:.1f}/"
                f"{100*ts['straight']:.1f}/{100*ts['soft_right']:.1f}/{100*ts['hard_right']:.1f}"
            )
            lines.append(
                f"| `{b['bin']}` | {b['phase']} | {b['acted_steps']:,} | {b['deaths']} | "
                f"{b['kills']} | "
                f"{b['time_averaged_length']:.2f} | "
                f"{b['mean_world_max_length']:.1f}/{b['peak_world_max_length']} | "
                f"{b['growth_per_1k_ticks']:+.2f} | {b['deaths_per_1k_ticks']:.3f} | "
                f"{b['kills_per_1k_ticks']:.3f} | {100.0 * b['boost_share']:.2f}% | "
                f"{b['mass_eaten_per_1k_ticks']:.1f}/{b['mass_shed_boost_per_1k_ticks']:.1f} | "
                f"{turn_s} | {100.0 * b['stuck_share']:.2f}% |"
            )

        lines.extend(
            [
                "",
                "## Metrics Binned by Snake Life Age (Post-Burn-in Window)",
                "",
                "| Life Age (ticks) | Acted Steps | Deaths | Kills | Len | Growth/1k | Deaths/1k "
                "| Kills/1k | Boost % | Eaten/Shed /1k | Turns (HL/SL/St/SR/HR %) |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for b in result["life_age_bins"]:
            ts = b["turn_level_shares"]
            turn_s = (
                f"{100*ts['hard_left']:.1f}/{100*ts['soft_left']:.1f}/"
                f"{100*ts['straight']:.1f}/{100*ts['soft_right']:.1f}/{100*ts['hard_right']:.1f}"
            )
            lines.append(
                f"| `{b['bin']}` | {b['acted_steps']:,} | {b['deaths']} | {b['kills']} | "
                f"{b['time_averaged_length']:.2f} | {b['growth_per_1k_ticks']:+.2f} | "
                f"{b['deaths_per_1k_ticks']:.3f} | {b['kills_per_1k_ticks']:.3f} | "
                f"{100.0 * b['boost_share']:.2f}% | "
                f"{b['mass_eaten_per_1k_ticks']:.1f}/{b['mass_shed_boost_per_1k_ticks']:.1f} | "
                f"{turn_s} |"
            )

        lines.extend(
            [
                "",
                "## Death Causes by Victim Length Bin (Post-Burn-in Window)",
                "",
                "| Victim Length | Total Deaths | Head-into-Body | Wall / Edge | Head-On | Self |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in result["death_causes"]["by_victim_length_bin"]:
            c = row["counts"]
            s = row["shares"]
            lines.append(
                f"| `{row['victim_length_bin']}` | {row['total_deaths']} | "
                f"{c['head_into_body']} ({100*s['head_into_body']:.1f}%) | "
                f"{c['wall']} ({100*s['wall']:.1f}%) | "
                f"{c['head_on']} ({100*s['head_on']:.1f}%) | "
                f"{c['self']} ({100*s['self']:.1f}%) |"
            )
        ov = result["death_causes"]["overall"]
        oc, os_ = ov["counts"], ov["shares"]
        lines.append(
            f"| **All Lengths** | **{ov['total_deaths']}** | "
            f"{oc['head_into_body']} ({100*os_['head_into_body']:.1f}%) | "
            f"{oc['wall']} ({100*os_['wall']:.1f}%) | "
            f"{oc['head_on']} ({100*os_['head_on']:.1f}%) | "
            f"{oc['self']} ({100*os_['self']:.1f}%) |"
        )

    return "\n".join(lines) + "\n"
