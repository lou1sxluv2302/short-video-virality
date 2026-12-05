"""README overview figure + the numbers behind the README TL;DR (report-writer, 2026-12-05).

Reads result files only - no model is fit, nothing per-post is written:
  data/results/h1_summary.csv                    SMP dev, 5-fold CV grouped by user (H1: all vs baseline)
  data/results/p3_holdout_h1.csv                 SMP hold-out, opened once (dev threshold = primary row)
  data/results_tiktok_self/t3_h1_metrics.csv     self-collected set: H1-acc pooled, H1-smp between/within account
  data/labels_tiktok_self/labels.parquet         (optional) set of analysed accounts, counted only
  data/external/tiktok/accounts.csv              (optional) how each account was found, counted only
Writes:
  reports/figures/overview.png                   two panels, aggregate numbers only
  reports/overview_numbers.md                    every number in the figure and TL;DR, EN and VI formats

    $env:PYTHONUTF8=1; .venv\\Scripts\\python.exe -m src.explain.overview_figure
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SMP_DEV = ROOT / "data" / "results" / "h1_summary.csv"
SMP_HOLD = ROOT / "data" / "results" / "p3_holdout_h1.csv"
TT_H1 = ROOT / "data" / "results_tiktok_self" / "t3_h1_metrics.csv"
TT_LABELS = ROOT / "data" / "labels_tiktok_self" / "labels.parquet"
TT_ACCOUNTS = ROOT / "data" / "external" / "tiktok" / "accounts.csv"
FIG = ROOT / "reports" / "figures" / "overview.png"
NUMBERS = ROOT / "reports" / "overview_numbers.md"
CMD = r"$env:PYTHONUTF8=1; .venv\Scripts\python.exe -m src.explain.overview_figure"

# dataviz reference palette slots 1-2, validated (light): identity = dataset, not result
COLORS = {"smp": "#257de0", "self": "#f47230"}
INK, MUTED, RULE = "#191919", "#666666", "#bbbbbb"


def en(x: float, nd: int = 3, sign: bool = True) -> str:
    return f"{x:+,.{nd}f}" if sign else f"{x:,.{nd}f}"


def vi(x: float, nd: int = 3, sign: bool = True) -> str:
    return en(x, nd, sign).replace(",", "_").replace(".", ",").replace("_", ".")


def one(df: pd.DataFrame, **kw) -> pd.Series:
    m = pd.Series(True, index=df.index)
    for k, v in kw.items():
        m &= df[k] == v
    sub = df[m]
    if len(sub) != 1:
        raise SystemExit(f"expected 1 row for {kw}, got {len(sub)}")
    return sub.iloc[0]


def load() -> dict:
    dev = pd.read_csv(SMP_DEV)
    hold = pd.read_csv(SMP_HOLD)
    tt = pd.read_csv(TT_H1)
    r_dev = one(dev, variant="with_duration", config="all")
    r_hold = one(hold, variant="with_duration", threshold="dev", config="all")
    r_hold_base = one(hold, variant="with_duration", threshold="dev", config="baseline")
    r_acc = one(tt, label="r_acc", variant="with_duration")
    r_smp = one(tt, label="r_smp", variant="with_duration")
    return {
        "smp_dev": (r_dev.delta_vs_baseline, r_dev.ci_lo, r_dev.ci_hi),
        "smp_hold": (r_hold.delta, r_hold.ci_lo, r_hold.ci_hi),
        "smp_hold_auc": r_hold.auc,
        "smp_hold_base_auc": r_hold_base.auc,
        "smp_hold_n": int(r_hold.n),
        "tt_acc": (r_acc.d_pooled, r_acc.d_pooled_lo, r_acc.d_pooled_hi),
        "tt_between": (r_smp.d_between, r_smp.d_between_lo, r_smp.d_between_hi),
        "tt_within": (r_smp.d_within, r_smp.d_within_lo, r_smp.d_within_hi),
        "tt_videos": int(r_acc.n_videos),
        "tt_accounts": int(r_acc.n_accounts),
    }


def account_routes() -> dict | None:
    """How the analysed accounts were found (counts only; no handle leaves this function)."""
    if not (TT_LABELS.exists() and TT_ACCOUNTS.exists()):
        return None
    handles = set(pd.read_parquet(TT_LABELS, columns=["handle"])["handle"])
    acc = pd.read_csv(TT_ACCOUNTS, usecols=["handle", "entry_route", "entry_hashtag"])
    acc = acc[acc["handle"].isin(handles)]
    return {"n_accounts": len(handles), "n_matched": len(acc),
            "routes": acc["entry_route"].value_counts().to_dict(),
            "hashtags": acc["entry_hashtag"].value_counts().to_dict()}


def draw(n: dict) -> None:
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1.15, 1]})

    def row(ax, y, est, color, marker, nd=3):
        x, lo, hi = est
        ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
        ax.plot([x], [y], marker=marker, ms=8, color=color, mec="white", mew=2, zorder=3)
        ax.text(hi + 0.008, y, f"{en(x, nd)}  [{en(lo, nd)}; {en(hi, nd)}]", va="center", fontsize=8, color=INK)

    def style(ax, xlim):
        ax.axvline(0, color=MUTED, lw=1, zorder=1)
        ax.set_xlim(*xlim)
        ax.tick_params(axis="y", length=0, labelsize=8.5, colors=INK)
        ax.tick_params(axis="x", labelsize=8, colors=MUTED)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(RULE)

    # left: H1 - does adding content features to the controls improve AUC?
    rows_l = [(3.0, n["smp_dev"], "smp", "o", "SMP-Video, dev\n(5-fold CV by user)"),
              (2.0, n["smp_hold"], "smp", "s", f"SMP-Video, hold-out\n(opened once, {n['smp_hold_n']} posts)"),
              (0.4, n["tt_acc"], "self", "D", "Self-collected, H1-acc\n(vs. own account; other label)")]
    for y, est, c, mk, _ in rows_l:
        row(axl, y, est, COLORS[c], mk, 3 if c == "smp" else 4)
    axl.axhline(1.2, color=RULE, lw=0.8, ls=(0, (2, 3)))
    axl.text(0.36, 1.27, "different label and design: not directly comparable", fontsize=7, color=MUTED,
             ha="right", va="bottom")
    axl.set_yticks([r[0] for r in rows_l], [r[4] for r in rows_l])
    axl.set_ylim(-0.2, 3.6)
    style(axl, (-0.06, 0.36))
    axl.set_xlabel("ΔAUC, all content groups vs. controls only (95% CI)", fontsize=8, color=MUTED)
    axl.set_title("H1: do content features add signal beyond the controls?", fontsize=10, loc="left", color=INK)

    # right: self-collected set, SMP-style label, split into between- and within-account parts
    rows_r = [(1.0, n["tt_between"], "Between accounts"), (0.0, n["tt_within"], "Within an account")]
    for y, est, _ in rows_r:
        row(axr, y, est, COLORS["self"], "D", 4)
    axr.set_yticks([r[0] for r in rows_r], [r[2] for r in rows_r])
    axr.set_ylim(-0.6, 1.6)
    style(axr, (-0.08, 0.30))
    axr.set_xlabel("ΔAUC by part, SMP-style label (95% CI)", fontsize=8, color=MUTED)
    axr.set_title("Self-collected set, SMP-style label: between vs. within", fontsize=10, loc="left", color=INK)

    handles = [plt.Line2D([], [], color=COLORS["smp"], marker="o", lw=2, label="SMP-Video (2022-2023)"),
               plt.Line2D([], [], color=COLORS["self"], marker="D", lw=2,
                          label=f"Self-collected ({n['tt_videos']:,} videos, {n['tt_accounts']} accounts, 2025-2026)")]
    fig.legend(handles=handles, loc="lower left", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.01, -0.02))
    fig.text(0.01, -0.075, "Correlational only. Bootstrap CIs resample users (SMP) or accounts (self-collected). "
             "Aggregate results; no per-post data.", fontsize=7, color=MUTED)
    fig.text(0.99, -0.075, "Powered by SMP Challenge", fontsize=7, color=MUTED, ha="right")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_numbers(n: dict, routes: dict | None) -> None:
    def est(key, nd=3):
        x, lo, hi = n[key]
        return (f"{en(x, nd)} [{en(lo, nd)}; {en(hi, nd)}]", f"{vi(x, nd)} [{vi(lo, nd)}; {vi(hi, nd)}]")

    rows = [
        ("SMP dev H1 ΔAUC (with duration)", *est("smp_dev"), "h1_summary.csv: with_duration/all"),
        ("SMP hold-out H1 ΔAUC (with duration)", *est("smp_hold"), "p3_holdout_h1.csv: with_duration/dev/all"),
        ("SMP hold-out AUC, all content", en(n["smp_hold_auc"], 2, False), vi(n["smp_hold_auc"], 2, False),
         "p3_holdout_h1.csv: auc"),
        ("SMP hold-out AUC, controls only", en(n["smp_hold_base_auc"], 2, False),
         vi(n["smp_hold_base_auc"], 2, False), "p3_holdout_h1.csv: baseline auc"),
        ("Self-collected H1-acc pooled ΔAUC", *est("tt_acc", 4), "t3_h1_metrics.csv: r_acc/with_duration d_pooled"),
        ("Self-collected R-smp between-account ΔAUC", *est("tt_between", 4), "t3_h1_metrics.csv: r_smp d_between"),
        ("Self-collected R-smp within-account ΔAUC", *est("tt_within", 4), "t3_h1_metrics.csv: r_smp d_within"),
    ]
    lines = ["# Overview numbers (auto-generated)", "",
             f"Generated by `{CMD}`. Figure: `reports/figures/overview.png`. Aggregate numbers only.", "",
             "| Quantity | EN | VI | Source |", "|---|---|---|---|"]
    lines += [f"| {a} | {b} | {c} | `{d}` |" for a, b, c, d in rows]
    if routes:
        r = routes["routes"]
        lines += ["", "## How the self-collected accounts were found (counts only)", "",
                  f"Analysed accounts: {routes['n_accounts']} (matched in screening list: {routes['n_matched']}).", "",
                  "| Entry route | Accounts |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in sorted(r.items(), key=lambda kv: -kv[1])]
        lines += ["", "Hashtag family for the `hashtag_edit` route: "
                  + ", ".join(f"{k} {v}" for k, v in routes["hashtags"].items()) + "."]
    NUMBERS.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    n = load()
    draw(n)
    write_numbers(n, account_routes())
    print(f"wrote {FIG.relative_to(ROOT)} and {NUMBERS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
