"""FPL Predictor: next gameweek's recommended team, season-by-season results and model diagnostics.

The app only reads files produced by Kedro pipelines; it does no modelling
itself. Build them (from the fpl-modelling directory) with:

    kedro run --pipeline update_tables        # fresh data from the FPL API
    kedro run --pipeline manager_ranks        # points-to-rank data (occasionally; slow)
    kedro run --pipeline app_data             # next pick, backtests, estimated ranks
    kedro run --pipeline model_comparison     # technical page: player-level accuracy
    kedro run --pipeline strategy_comparison  # technical page: transfer planning

Run the app from the repo root with:

    streamlit run App/streamlit_app.py

Pages use st.navigation, so changing a control re-runs only the current page
and never sends you back to the first one.
"""

import html
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="FPL Predictor", page_icon="⚽", layout="wide")

APP_DIR = Path(__file__).resolve().parent
# Repo layout (App/ next to fpl-modelling/) and the Docker layout (both under /app).
PROJECT_CANDIDATES = [APP_DIR.parent / "fpl-modelling", APP_DIR / "fpl-modelling"]
PROJECT_DIR = next((p for p in PROJECT_CANDIDATES if (p / "pyproject.toml").exists()), None)
DATA_DIR = Path(
    os.environ.get("FPL_APP_DATA_DIR")
    or (PROJECT_DIR / "data" / "08_reporting" / "app" if PROJECT_DIR else APP_DIR / "data")
)
TECH_DIR = DATA_DIR / "technical"

# Series colours: the validated reference palette's categorical slots. Slot 1 (blue) is the
# model and slot 2 (orange) the average manager everywhere; charts comparing several
# variants use slots 1, 3 and 4, so orange keeps its meaning.
MODEL, AVERAGE = "#257de0", "#f47230"
SERIES = ["#257de0", "#00b894", "#f2a600"]
INK, INK_2, NEUTRAL, GRID, AXIS = "#191919", "#5f6368", "#9aa0a6", "#ececec", "#d0d4d9"
FONT = "Inter, -apple-system, 'Segoe UI', Roboto, sans-serif"

POSITIONS = ["Goalkeeper", "Defender", "Midfielder", "Forward"]
CHIP_NAMES = {"wildcard": "Wildcard", "free_hit": "Free hit", "bench_boost": "Bench boost",
              "triple_captain": "Triple captain"}
CHIP_SHORT = {"wildcard": "WC", "free_hit": "FH", "bench_boost": "BB", "triple_captain": "TC"}
STRATEGY_LABELS = {"chips": "FPL rules + chips", "transfers": "FPL rules, no chips",
                   "free_rebuild": "New squad every week"}
BUILD_PIPELINES = ["update_tables", "app_data"]  # fresh data from the FPL API, then the app's files

CSS = """
<style>
.block-container { padding-top: 4.2rem; max-width: 1240px; }
h2, h3, h4, h5 { letter-spacing: -0.01em; }
.hero { background: linear-gradient(120deg, #0b1626 0%, #12305a 55%, #1b4f8f 100%); color: #fff;
        border-radius: 18px; padding: 26px 30px; display: flex; justify-content: space-between;
        align-items: flex-end; gap: 24px; flex-wrap: wrap; margin-bottom: 14px; }
.hero .eyebrow { text-transform: uppercase; letter-spacing: .14em; font-size: .72rem; font-weight: 600; color: #9cc3f5; }
.hero h1 { color: #fff; font-size: 2.2rem; line-height: 1.15; margin: 6px 0 4px; padding: 0; font-weight: 700; letter-spacing: -0.02em; }
.hero .sub { color: #c9daef; font-size: .92rem; }
.hero .warn { margin-top: 10px; display: inline-block; background: rgba(251,179,21,.16); color: #ffd98a;
              border: 1px solid rgba(251,179,21,.4); border-radius: 8px; padding: 4px 10px; font-size: .8rem; }
.hero-stats { display: flex; gap: 10px; flex-wrap: wrap; }
.hero-stat { background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.14); border-radius: 12px;
             padding: 10px 16px; min-width: 112px; }
.hero-stat .label { font-size: .68rem; text-transform: uppercase; letter-spacing: .1em; color: #9cc3f5; }
.hero-stat .value { font-size: 1.45rem; font-weight: 700; color: #fff; white-space: nowrap; }

.page-head { margin: 0 0 14px; }
.page-head .eyebrow { text-transform: uppercase; letter-spacing: .14em; font-size: .72rem; font-weight: 600; color: #257de0; }
.page-head h1 { font-size: 2rem; margin: 4px 0 2px; padding: 0; font-weight: 700; letter-spacing: -0.02em; color: #191919; }
.page-head .sub { color: #5f6368; font-size: .95rem; max-width: 860px; }
.section { border-top: 1px solid #e6e8eb; margin: 26px 0 6px; padding-top: 18px; }
.section .eyebrow { text-transform: uppercase; letter-spacing: .12em; font-size: .7rem; font-weight: 600; color: #5f6368; }
.section h3 { margin: 2px 0 2px; padding: 0; font-size: 1.35rem; color: #191919; }
.section .sub { color: #5f6368; font-size: .9rem; max-width: 900px; }
.callout { background: #f3f8fe; border: 1px solid #d5e6fb; border-radius: 12px; padding: 12px 16px;
           color: #191919; font-size: .92rem; margin: 6px 0 10px; }

.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin: 6px 0 4px; }
.kpi { background: #f6f7f9; border: 1px solid #e6e8eb; border-radius: 14px; padding: 14px 18px; }
.kpi .label { font-size: .72rem; text-transform: uppercase; letter-spacing: .08em; color: #5f6368; font-weight: 600; }
.kpi .value { font-size: 1.75rem; font-weight: 700; color: #191919; line-height: 1.2; margin-top: 4px; }
.kpi .note { font-size: .82rem; color: #5f6368; margin-top: 2px; }
.up { color: #006c10; font-weight: 600; } .down { color: #b3261e; font-weight: 600; }

.seasons { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 4px 0 8px; }
.season-card { border: 1px solid #e6e8eb; border-radius: 14px; padding: 14px 16px; background: #fff; }
.season-card.current { border-color: #257de0; box-shadow: inset 0 0 0 1px #257de0; }
.season-card .label { font-size: .78rem; color: #5f6368; font-weight: 600; }
.season-card .big { font-size: 1.6rem; font-weight: 700; color: #191919; margin-top: 2px; }
.season-card .small { font-size: .8rem; color: #5f6368; }

.pitch { position: relative; border-radius: 16px; padding: 18px 8px 14px; overflow: hidden;
         background: repeating-linear-gradient(180deg, #2f8a4a 0 58px, #2a7f43 58px 116px);
         box-shadow: inset 0 0 0 3px rgba(255,255,255,.55); }
.pitch .box { position: absolute; left: 50%; top: 0; transform: translateX(-50%); width: 46%; height: 21%;
              border: 2px solid rgba(255,255,255,.45); border-top: none; }
.pitch .six { position: absolute; left: 50%; top: 0; transform: translateX(-50%); width: 20%; height: 8%;
              border: 2px solid rgba(255,255,255,.45); border-top: none; }
.prow { position: relative; z-index: 1; display: flex; justify-content: center; gap: 12px; margin: 8px 0 14px; }
.player { width: 116px; text-align: center; }
.shirt { position: relative; margin: 0 auto; width: 50px; height: 50px; border-radius: 50%; background: #fff;
         color: #0b1626; display: flex; align-items: center; justify-content: center; font-weight: 700;
         font-size: .78rem; box-shadow: 0 3px 8px rgba(0,0,0,.28); }
.armband { position: absolute; top: -5px; right: -7px; background: #0b1626; color: #fff; width: 21px; height: 21px;
           border-radius: 50%; font-size: .66rem; font-weight: 700; display: flex; align-items: center;
           justify-content: center; border: 2px solid #fff; }
.flag { position: absolute; bottom: -6px; right: -12px; background: #fbb315; color: #191919; border-radius: 8px;
        padding: 0 5px; font-size: .62rem; font-weight: 700; border: 2px solid #fff; }
.dgw { position: absolute; bottom: -6px; left: -12px; background: #fff; color: #0b1626; border-radius: 8px;
       padding: 0 5px; font-size: .62rem; font-weight: 700; border: 2px solid #0b1626; }
.plate { margin-top: 8px; border-radius: 8px; overflow: hidden; box-shadow: 0 2px 6px rgba(0,0,0,.2); }
.plate .name { background: #fff; color: #191919; font-weight: 600; font-size: .8rem; padding: 3px 4px;
               white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.plate .fix { background: #0b1626; color: #d6e2f0; font-size: .68rem; padding: 2px 4px;
              white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.plate .pts { background: #e8f1fc; color: #0b1626; font-weight: 700; font-size: .8rem; padding: 2px 4px; }
.bench { background: #f6f7f9; border: 1px solid #e6e8eb; border-radius: 14px; padding: 12px 8px 10px; margin-top: 12px; }
.bench .title { font-size: .72rem; text-transform: uppercase; letter-spacing: .08em; color: #5f6368;
                font-weight: 600; text-align: center; margin-bottom: 6px; }
.bench .prow { margin: 4px 0; }

.side-card { border: 1px solid #e6e8eb; border-radius: 14px; padding: 14px 16px; margin-bottom: 12px; background: #fff; }
.side-card .label { font-size: .72rem; text-transform: uppercase; letter-spacing: .08em; color: #5f6368; font-weight: 600; }
.side-card .value { font-size: 1.15rem; font-weight: 700; color: #191919; margin-top: 2px; }
.side-card .note { font-size: .84rem; color: #5f6368; }
.side-card ul { margin: 6px 0 0 0; padding-left: 18px; font-size: .86rem; color: #191919; }

.chips { display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 12px; }
.chip-card { border: 1px solid #e6e8eb; border-radius: 14px; padding: 12px 16px; background: #fff; }
.chip-card .head { display: flex; justify-content: space-between; align-items: baseline; }
.chip-card .name { font-weight: 700; color: #191919; }
.chip-card .gw { font-size: .8rem; color: #5f6368; font-weight: 600; }
.chip-card .row { display: flex; justify-content: space-between; font-size: .84rem; color: #5f6368; margin-top: 4px; }
.chip-card .row b { color: #191919; }
code.cmd { background: #f6f7f9; border: 1px solid #e6e8eb; border-radius: 6px; padding: 1px 6px; }
</style>
"""


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def _optional(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)


# The modification time is an argument so the cache reloads when a pipeline rewrites the files
# (an argument named with a leading underscore would be left out of the cache key).
@st.cache_data
def load_data(mtime: float) -> dict:
    return {
        "meta": json.loads((DATA_DIR / "meta.json").read_text()),
        "pick": pd.read_parquet(DATA_DIR / "next_pick.parquet"),
        "gws": pd.read_parquet(DATA_DIR / "backtest_gameweeks.parquet"),
        "picks": pd.read_parquet(DATA_DIR / "backtest_picks.parquet"),
        "players": pd.read_parquet(DATA_DIR / "backtest_players.parquet"),
        "ranks": _optional(DATA_DIR / "season_ranks.parquet"),
        "curves": _optional(DATA_DIR / "rank_curves.parquet"),
    }


@st.cache_data
def load_technical(mtime: float) -> dict:
    files = {
        "mc_weekly": "model_comparison_weekly.parquet",
        "mc_summary": "model_comparison_summary.csv",
        "sc_gws": "strategy_comparison_gameweeks.parquet",
        "sc_summary": "strategy_comparison_summary.csv",
        "runs_models": "mlflow_model_comparison_runs.parquet",
        "runs_strategies": "mlflow_strategy_comparison_runs.parquet",
        "runs_builds": "mlflow_backtest_runs.parquet",
    }
    return {key: _optional(TECH_DIR / name) for key, name in files.items()}


def _latest_mtime(folder: Path) -> float:
    return max((p.stat().st_mtime for p in folder.glob("*") if p.is_file()), default=0.0) if folder.exists() else 0.0


def run_build():
    """Run the Kedro pipelines that refresh the data and rebuild the app's files; stop at the first failure."""
    env = {**os.environ, "KEDRO_DISABLE_TELEMETRY": "1"}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(PROJECT_DIR / "src"), env.get("PYTHONPATH")]))
    for pipeline in BUILD_PIPELINES:
        proc = subprocess.run(
            [sys.executable, "-m", "kedro", "run", "--pipeline", pipeline],
            cwd=PROJECT_DIR, env=env, capture_output=True, text=True,
        )
        if proc.returncode != 0:
            break
    return proc


# --------------------------------------------------------------------------
# Formatting helpers
# --------------------------------------------------------------------------

def esc(value) -> str:
    return html.escape(str(value))


def fmt_time(iso: str) -> str:
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).strftime("%a %d %b, %H:%M UTC")


def until(iso: str) -> str:
    delta = datetime.fromisoformat(iso.replace("Z", "+00:00")) - datetime.now(timezone.utc)
    if delta.total_seconds() <= 0:
        return "deadline passed"
    days, hours = delta.days, delta.seconds // 3600
    return f"in {days}d {hours}h" if days else f"in {hours}h {delta.seconds % 3600 // 60}m"


def fmt_rank(rank: float) -> str:
    return f"{rank / 1e6:.1f}M" if rank >= 1e6 else f"{rank / 1e3:.0f}k" if rank >= 1e4 else f"{rank:,.0f}"


def fmt_top(pct: float) -> str:
    return f"Top {pct:.1f}%" if pct < 10 else f"Top {pct:.0f}%"


def signed(value: float, unit: str = "", digits: int = 0) -> str:
    """A signed number with an arrow, so the direction never relies on colour alone."""
    cls, arrow = ("up", "▲") if value > 0 else ("down", "▼") if value < 0 else ("", "")
    return f'<span class="{cls}">{arrow} {value:+,.{digits}f}{unit}</span>'


def kpi_cards(cards) -> None:
    body = "".join(
        f'<div class="kpi"><div class="label">{esc(label)}</div><div class="value">{value}</div>'
        f'<div class="note">{note}</div></div>'
        for label, value, note in cards
    )
    st.html(f'<div class="kpis">{body}</div>')


def page_head(eyebrow: str, title: str, sub: str) -> None:
    st.html(f'<div class="page-head"><div class="eyebrow">{esc(eyebrow)}</div><h1>{esc(title)}</h1>'
            f'<div class="sub">{sub}</div></div>')


def section(eyebrow: str, title: str, sub: str = "") -> None:
    st.html(f'<div class="section"><div class="eyebrow">{esc(eyebrow)}</div><h3>{esc(title)}</h3>'
            f'<div class="sub">{sub}</div></div>')


def style(fig: go.Figure, y_title: str, height: int = 340, x_title: str = "Gameweek") -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=6, r=6, t=30, b=6),
        font=dict(family=FONT, color=INK_2, size=12),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified", hoverlabel=dict(bgcolor="white", font=dict(color=INK, family=FONT)),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title=None, font=dict(color=INK)),
    )
    fig.update_xaxes(title=x_title, showgrid=False, linecolor=AXIS, ticks="outside", tickcolor=AXIS)
    fig.update_yaxes(title=y_title, gridcolor=GRID, zeroline=False, linecolor=AXIS)
    return fig


def chart(fig: go.Figure) -> None:
    st.plotly_chart(fig, config={"displayModeBar": False})


def table(df: pd.DataFrame, formats: dict | None = None, **column_config) -> None:
    """A dataframe with number formats. A baseline's difference from itself (Δ and ± columns) is stored as
    missing; show it as the zero it is, since Streamlit renders missing numbers as "None"."""
    df = df.fillna({c: 0 for c in df if str(c).startswith(("Δ", "±"))})
    formats = {c: f for c, f in (formats or {}).items() if c in df}
    st.dataframe(df.style.format(formats, na_rep="–"), hide_index=True, width="stretch",
                 column_config=column_config or None)


def keep(*keys: str) -> None:
    """Keep these widgets' values when the user switches page and comes back."""
    for key in keys:
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]


# --------------------------------------------------------------------------
# Sidebar and data
# --------------------------------------------------------------------------

st.html(CSS)

with st.sidebar:
    st.markdown("### ⚽ FPL Predictor")
    if PROJECT_DIR is not None:
        st.caption("Pull the latest FPL data, retrain, pick again and replay this season so far "
                   "(runs the `update_tables` and `app_data` Kedro pipelines). Takes a few minutes.")
        if st.button("Refresh data & predictions", width="stretch", type="primary"):
            with st.spinner("Fetching data and retraining..."):
                proc = run_build()
            if proc.returncode == 0:
                st.cache_data.clear()
                st.success("Updated.")
            else:
                st.error("Refresh failed.")
                st.code((proc.stderr or proc.stdout)[-3000:])

if not (DATA_DIR / "meta.json").exists():
    st.title("FPL Predictor")
    st.info(
        "No predictions yet. Build them from the `fpl-modelling` directory with:\n\n"
        "`kedro run --pipeline update_tables` then `kedro run --pipeline app_data`\n\n"
        "or use **Refresh** in the sidebar."
    )
    st.stop()

data = load_data((DATA_DIR / "meta.json").stat().st_mtime)
tech = load_technical(_latest_mtime(TECH_DIR))
meta, pick, all_gws, all_picks, all_players, ranks, curves = (
    data[k] for k in ("meta", "pick", "gws", "picks", "players", "ranks", "curves"))
uses_injury_flags = "next_week_chance_of_playing" in meta.get("features", [])

with st.sidebar:
    st.divider()
    st.caption(f"Season {meta['season']} · model {meta['model_num']}  \nBuilt {fmt_time(meta['built_at'])}")

keep("season_choice", "rules_choice", "calib_season")


# --------------------------------------------------------------------------
# Page: next gameweek
# --------------------------------------------------------------------------

def player_token(p: pd.Series) -> str:
    armband = '<div class="armband">C</div>' if p.is_captain else '<div class="armband">V</div>' if p.is_vice_captain else ""
    flag = ""
    if p.status != "a":
        chance = f"{int(p.chance_of_playing)}%" if pd.notna(p.chance_of_playing) else "?"
        flag = f'<div class="flag" title="{esc(p.news or "Flagged")}">{chance}</div>'
    dgw = '<div class="dgw">×2</div>' if p.get("fixtures", 1) > 1 else ""
    venue = "H" if p.is_home == 1 else "A"
    shown_pts = p.predicted_points * (2 if p.is_captain else 1)
    return (
        f'<div class="player"><div class="shirt">{esc(p.team_short)}{armband}{flag}{dgw}</div>'
        f'<div class="plate"><div class="name">{esc(p.web_name)}</div>'
        f'<div class="fix">v {esc(p.opponent)} ({venue})</div>'
        f'<div class="pts">{shown_pts:.1f} pts</div></div></div>'
    )


def page_next() -> None:
    captain_web = pick.loc[pick.is_captain, "web_name"].iloc[0]
    stale = (f'<div class="warn">⚠ Built before GW{meta["next_gameweek"] - 1} finished: refresh once it\'s over '
             "for a better pick.</div>") if meta["data_includes_unfinished_gameweek"] else ""
    stats = [("Predicted pts", f"{meta['predicted_points']:.0f}"), ("Squad cost", f"£{meta['squad_cost']:.1f}m"),
             ("Formation", meta["formation"]), ("Captain", esc(captain_web))]
    st.html(f"""
    <div class="hero">
      <div>
        <div class="eyebrow">FPL Predictor · {esc(meta['season'])} season</div>
        <h1>Gameweek {meta['next_gameweek']} pick</h1>
        <div class="sub">Deadline {fmt_time(meta['deadline'])} ({until(meta['deadline'])}) · model {meta['model_num']}</div>
        {stale}
      </div>
      <div class="hero-stats">
        {''.join(f'<div class="hero-stat"><div class="label">{k}</div><div class="value">{v}</div></div>' for k, v in stats)}
      </div>
    </div>
    """)

    left, right = st.columns([2.1, 1], gap="large")
    starters = pick[pick.is_starter]
    with left:
        rows = "".join(
            '<div class="prow">' + "".join(
                player_token(p) for _, p in
                starters[starters.position == pos].sort_values("predicted_points", ascending=False).iterrows()
            ) + "</div>"
            for pos in POSITIONS
        )
        bench = pick[~pick.is_starter].assign(gk=lambda d: d.position == "Goalkeeper")
        bench = bench.sort_values(["gk", "predicted_points"], ascending=[False, False])
        st.html(
            f'<div class="pitch"><div class="box"></div><div class="six"></div>{rows}</div>'
            f'<div class="bench"><div class="title">Bench · {bench.predicted_points.sum():.1f} predicted pts</div>'
            f'<div class="prow">{"".join(player_token(p) for _, p in bench.iterrows())}</div></div>'
        )
        st.caption("Points shown are predicted for the gameweek, doubled for the captain. "
                   "×2 = double gameweek; a yellow tag shows FPL's chance of playing for flagged players.")

    with right:
        cap = pick[pick.is_captain].iloc[0]
        vice = pick[pick.is_vice_captain].iloc[0]
        st.html(
            f'<div class="side-card"><div class="label">Captain</div><div class="value">{esc(cap.web_name)}</div>'
            f'<div class="note">{esc(cap.team_short)} v {esc(cap.opponent)} · {cap.predicted_points:.1f} pts predicted, '
            f'doubled to {2 * cap.predicted_points:.1f}. Vice-captain: {esc(vice.web_name)}.</div></div>'
            f'<div class="side-card"><div class="label">Budget</div><div class="value">£{meta["squad_cost"]:.1f}m</div>'
            f'<div class="note">£{100 - meta["squad_cost"]:.1f}m left in the bank of £100m.</div></div>'
        )
        flagged = pick[pick.status != "a"]
        if len(flagged):
            items = "".join(f"<li><b>{esc(r.web_name)}</b>: {esc(r.news or 'flagged')}</li>" for r in flagged.itertuples())
            note = ("FPL's chance of playing is one of the model's inputs, so these predictions already allow for it."
                    if uses_injury_flags else "The model doesn't read injury news, so these are flagged, not excluded.")
            st.html(f'<div class="side-card"><div class="label">⚠ Availability doubts</div>'
                    f'<div class="note">{note}</div><ul>{items}</ul></div>')
        by_pos = starters.groupby("position").predicted_points.sum().reindex(POSITIONS).fillna(0)
        items = "".join(f"<li>{pos}s: <b>{pts:.1f}</b></li>" for pos, pts in by_pos.items())
        st.html(f'<div class="side-card"><div class="label">Where the points come from</div>'
                f'<div class="note">Predicted points of the starting XI by position, before the captain\'s double.</div>'
                f'<ul>{items}</ul></div>')

    with st.expander("Full squad table"):
        st.dataframe(
            pick.assign(
                role=lambda d: np.where(d.is_captain, "Captain", np.where(d.is_vice_captain, "Vice-captain",
                                        np.where(d.is_starter, "Starter", "Bench"))),
                venue=lambda d: d.is_home.map({1: "H", 0: "A"}),
            )[["web_name", "team_short", "position", "role", "opponent", "venue", "price", "predicted_points", "status", "news"]]
            .rename(columns={"web_name": "Player", "team_short": "Team", "position": "Position", "role": "Role",
                             "opponent": "Opponent", "venue": "H/A", "price": "Price (£m)",
                             "predicted_points": "Predicted pts", "status": "Status", "news": "News"}),
            hide_index=True, width="stretch",
            column_config={"Predicted pts": st.column_config.NumberColumn(format="%.1f"),
                           "Price (£m)": st.column_config.NumberColumn(format="%.1f")},
        )


# --------------------------------------------------------------------------
# Page: seasons
# --------------------------------------------------------------------------

def rank_row_for(season: str, strategy: str):
    r = ranks[(ranks.season == season) & (ranks.strategy == strategy)] if len(ranks) else ranks
    return r.iloc[0] if len(r) else None


def average_percentile(season: str, average_total: float) -> float:
    curve = curves[curves.season == season] if len(curves) else curves
    if curve.empty:
        return np.nan
    return float(np.exp(np.interp(average_total, curve.total_points, np.log(curve.percentile))))


def season_summary(strategy: str) -> pd.DataFrame:
    """One row per season for the chosen rules: points, margin over the average, estimated finish."""
    rows = []
    for season in sorted(all_gws.season.unique(), reverse=True):
        g = all_gws[(all_gws.season == season) & (all_gws.strategy == strategy)].sort_values("gameweek")
        if g.empty:
            continue
        known = g[g.average_manager_points.notna()]
        diff = known.model_points - known.average_manager_points
        r = rank_row_for(season, strategy)
        totals = all_gws[all_gws.season == season].groupby("strategy").model_points.sum()
        row = {
            "season": season,
            "current": season == meta["season"],
            "first_gw": int(g.gameweek.min()), "last_gw": int(g.gameweek.max()), "weeks": len(g),
            "points": int(g.model_points.sum()),
            "average_points": float(known.average_manager_points.sum()),
            "margin": float(diff.sum()),
            "margin_per_week": float(diff.mean()) if len(diff) else np.nan,
            "weeks_ahead": int((diff > 0).sum()), "weeks_compared": len(diff),
            "hits": int(g.hit_points.sum()), "transfers": float(g.transfers.sum()),
            "chips_effect": float(totals["chips"] - totals["transfers"])
            if strategy == "chips" and {"chips", "transfers"} <= set(totals.index) else np.nan,
            "top": np.nan, "top_best": np.nan, "top_worst": np.nan, "average_top": np.nan,
        }
        if r is not None:
            compared = diff[known.gameweek <= r.gameweek].sum()
            row.update(top=r.percentile, top_best=100 * r.rank_best / r.total_players,
                       top_worst=100 * r.rank_worst / r.total_players, rank=r["rank"],
                       total_players=r.total_players,
                       average_top=average_percentile(season, r.model_total - compared))
        rows.append(row)
    return pd.DataFrame(rows)


def seasons_overview(strategy: str) -> None:
    summary = season_summary(strategy)
    if summary.empty:
        st.info("No backtest for these rules yet.")
        return
    finished = summary[~summary.current]

    cards = []
    for r in summary.itertuples():
        big = fmt_top(r.top) if np.isfinite(r.top) else f"{r.points:,} pts"
        label = f"{r.season} · {'so far' if r.current else 'final'}"
        cards.append(
            f'<div class="season-card{" current" if r.current else ""}"><div class="label">{label}</div>'
            f'<div class="big">{big}</div><div class="small">{r.points:,} pts · {signed(r.margin)} vs average</div></div>'
        )
    st.html(f'<div class="seasons">{"".join(cards)}</div>')

    if len(finished) and finished.top.notna().any():
        st.html(
            f'<div class="callout">Over {len(finished)} finished seasons the model would have finished between '
            f'<b>{fmt_top(finished.top.min()).lower()}</b> and <b>{fmt_top(finished.top.max()).lower()}</b> of all FPL '
            f'managers, beating the average manager by <b>{finished.margin.mean():+.0f} points a season</b> '
            f'({finished.margin_per_week.mean():+.1f} a week) and outscoring them in '
            f'{finished.weeks_ahead.sum()} of {finished.weeks_compared.sum()} gameweeks.</div>'
        )

    left, right = st.columns([1.25, 1], gap="large")
    labels = [f"{s} (so far)" if c else s for s, c in zip(summary.season, summary.current)]
    with left:
        st.markdown("##### Estimated finishing position")
        ranked = summary.assign(label=labels).dropna(subset=["top"])
        if len(ranked):
            fig = go.Figure()
            fig.add_scatter(x=ranked.average_top, y=ranked.label, mode="markers", name="Average manager",
                            marker=dict(size=11, color=AVERAGE, symbol="diamond", line=dict(color="white", width=2)),
                            hovertemplate="Average manager: top %{x:.0f}%<extra></extra>")
            fig.add_scatter(x=ranked.top, y=ranked.label, mode="markers", name="Model team",
                            marker=dict(size=12, color=MODEL, line=dict(color="white", width=2)),
                            error_x=dict(type="data", symmetric=False, array=ranked.top_worst - ranked.top,
                                         arrayminus=ranked.top - ranked.top_best, color=MODEL, thickness=1.5, width=6),
                            customdata=np.stack([ranked.top_best, ranked.top_worst], axis=1),
                            hovertemplate="Model: top %{x:.0f}% (luck range %{customdata[0]:.0f}-%{customdata[1]:.0f}%)"
                                          "<extra></extra>")
            hi = float(np.nanmax([ranked.top_worst.max(), ranked.average_top.max()])) * 1.1
            fig = style(fig, "", height=60 + 52 * len(ranked), x_title="Finishing position (top %, better to the right)")
            fig.update_xaxes(range=[min(hi, 100), 0], ticksuffix="%", showgrid=True, gridcolor=GRID)
            fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
            fig.update_layout(hovermode="closest", margin=dict(l=6, r=6, t=40, b=6))
            chart(fig)
            st.caption("Bars: luck range, one standard deviation of the season total either side. Adding up "
                       "each week's average score lands just above the median manager, around the top 45%.")
        else:
            st.info("Rank estimates need `kedro run --pipeline manager_ranks`, then `app_data`.")
    with right:
        st.markdown("##### Points ahead of the average manager")
        fig = go.Figure(go.Bar(
            x=summary.margin, y=labels, orientation="h", marker=dict(color=MODEL, cornerradius=4),
            text=[f"{m:+,.0f}" for m in summary.margin], textposition="outside", cliponaxis=False,
            textfont=dict(color=INK), customdata=summary.margin_per_week,
            hovertemplate="%{x:+,.0f} pts (%{customdata:+.1f} a week)<extra></extra>"))
        fig.add_vline(x=0, line=dict(color=AXIS, width=1))
        fig = style(fig, "", height=60 + 52 * len(summary), x_title="Season total vs the average manager")
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False)
        fig.update_layout(hovermode="closest", showlegend=False, margin=dict(l=6, r=40, t=40, b=6))
        chart(fig)
        st.caption("Over the weeks the model played; the current season so far.")

    table = summary.assign(
        Season=labels,
        GWs=[f"{a}-{b}" for a, b in zip(summary.first_gw, summary.last_gw)],
        Finish=[fmt_top(t) if np.isfinite(t) else "" for t in summary.top],
        Luck=[f"{b:.0f}-{w:.0f}%" if np.isfinite(b) else "" for b, w in zip(summary.top_best, summary.top_worst)],
        Ahead=[f"{a} of {n}" for a, n in zip(summary.weeks_ahead, summary.weeks_compared)],
    )
    columns = {"Season": "Season", "GWs": "Gameweeks", "points": "Points", "average_points": "Average manager",
               "margin": "Margin", "Ahead": "Weeks ahead", "Finish": "Est. finish", "Luck": "Luck range"}
    if strategy != "free_rebuild":
        columns["hits"] = "Hit points"
    if strategy == "chips":
        columns["chips_effect"] = "Chips' effect"
    st.dataframe(table[list(columns)].rename(columns=columns), hide_index=True, width="stretch",
                 column_config={"Average manager": st.column_config.NumberColumn(format="%.0f"),
                                "Margin": st.column_config.NumberColumn(format="%+.0f"),
                                "Chips' effect": st.column_config.NumberColumn(format="%+.0f")})


def season_detail(season_sel: str, strategy: str) -> None:
    uses_transfers = strategy != "free_rebuild"
    is_current = season_sel == meta["season"]
    season_gws = all_gws[all_gws.season == season_sel]
    season_totals = season_gws.groupby("strategy").model_points.sum()
    gws = season_gws[season_gws.strategy == strategy].sort_values("gameweek")
    picks = all_picks[(all_picks.season == season_sel) & (all_picks.strategy == strategy)]
    rank_row = rank_row_for(season_sel, strategy)

    earlier = [s for s in meta.get("training_seasons", []) if s < season_sel]
    trained_on = (f"all of {', '.join(earlier)} plus " if earlier else "")
    horizon = int(meta.get("transfer_horizon", 1))
    planning = (f" Transfers are planned over the next {horizon} gameweeks and re-planned every week."
                if horizon > 1 else "")
    rules_text = {
        "chips": "Plays the season as a manager would: a free squad in the first week, then one free transfer a "
                 "week (banking up to 5; 2 before 2024-25), 4 points off per extra transfer, selling prices that "
                 "keep half of any rise, and the season's chips, each played when its predicted gain beats the "
                 "value of waiting." + planning,
        "transfers": "The same transfer rules, without chips. The average manager's score does include chips."
                     + planning,
        "free_rebuild": "Picks a brand-new squad every week with no transfer costs, which a real manager can't do. "
                        "It measures how well the model ranks players, not a score you could have achieved.",
    }[strategy]
    st.caption(
        f"GW{int(gws.gameweek.min())}-{int(gws.gameweek.max())}: each week the model was trained on {trained_on}"
        f"{'this' if is_current else 'that'} season's earlier gameweeks only. {rules_text}"
    )

    known = gws[gws.average_manager_points.notna()]
    diff = known.model_points - known.average_manager_points
    pts, margin = int(gws.model_points.sum()), float(diff.sum())
    cards = [(f"Points GW{int(gws.gameweek.min())}-{int(gws.gameweek.max())}", f"{pts:,}",
              f"{signed(margin)} vs the average manager" if len(known) else "no average recorded")]
    if rank_row is not None:
        when = "final" if rank_row.final else f"after GW{int(rank_row.gameweek)}"
        cards.append((f"Estimated rank ({when})", fmt_top(rank_row.percentile),
                      f"≈{fmt_rank(rank_row['rank'])} of {fmt_rank(rank_row.total_players)} · luck range "
                      f"{fmt_rank(rank_row.rank_best)}-{fmt_rank(rank_row.rank_worst)}"))
    if len(known):
        cards.append(("Weeks beating the average", f"{int((diff > 0).sum())} of {len(known)}",
                      f"best {diff.max():+.0f}, worst {diff.min():+.0f}"))
    if strategy == "chips" and "transfers" in season_totals:
        cards.append(("Chips' effect", signed(season_totals["chips"] - season_totals["transfers"], " pts"),
                      "vs the same model and transfers without chips"))
    elif uses_transfers:
        cards.append(("Points lost to hits", f"{int(gws.hit_points.sum())}", f"{int(gws.transfers.sum())} transfers"))
    else:
        cards.append(("Avg error per player", f"{gws.player_mae.mean():.2f} pts", "mean absolute error, all players"))
    kpi_cards(cards)
    if rank_row is not None:
        filled = ", ".join(f"GW{int(g)}" for g in rank_row.filled_gameweeks)
        st.caption(
            f"Rank estimated from a sample of {int(rank_row.samples)} managers' public FPL histories. "
            f"{filled + ' counted at the average manager score (the model can’t predict them). ' if filled else ''}"
            f"Luck range: ±{rank_row.points_spread:.0f} points, one standard deviation of a season's total "
            "given the model's week-to-week swings."
            + (" The model's total is above every sampled manager, so its rank is an upper bound."
               if rank_row.beyond_samples else "")
        )

    # Running margin and finishing position
    left, right = st.columns([1.35, 1], gap="large")
    chip_weeks = gws[gws.chip.notna()] if "chip" in gws.columns else gws.iloc[:0]
    with left:
        st.markdown("##### Points ahead of the average manager, week by week")
        if len(known):
            running = diff.cumsum()
            fig = go.Figure()
            fig.add_scatter(x=known.gameweek, y=running, mode="lines", name="Model team",
                            line=dict(color=MODEL, width=2), fill="tozeroy", fillcolor="rgba(37,125,224,0.10)",
                            hovertemplate="%{y:+.0f} pts<extra></extra>")
            fig.add_hline(y=0, line=dict(color=NEUTRAL, width=1, dash="dot"))
            marks = chip_weeks[chip_weeks.gameweek.isin(known.gameweek)]
            if len(marks):
                # Labels go above the line, except below when chips are a week or two apart.
                positions, above = [], False
                for gap in marks.gameweek.diff().fillna(99):
                    above = not above if gap <= 2 else True
                    positions.append("top center" if above else "bottom center")
                fig.add_scatter(x=marks.gameweek, y=running.reindex(marks.index), mode="markers+text",
                                text=marks.chip.map(CHIP_SHORT), textposition=positions,
                                textfont=dict(color=INK, size=11),
                                marker=dict(size=10, color=MODEL, line=dict(color="white", width=2)),
                                showlegend=False, customdata=marks.chip.map(CHIP_NAMES),
                                hovertemplate="%{customdata}<extra></extra>")
            chart(style(fig, "Cumulative points vs average").update_layout(showlegend=False))
            if len(marks):
                st.caption("Chip weeks: " + ", ".join(f"{v} {CHIP_NAMES[k].lower()}" for k, v in CHIP_SHORT.items()) + ".")
        else:
            st.info("The average manager score isn't available for this season.")

    with right:
        st.markdown("##### Where that finishes")
        curve = curves[curves.season == season_sel] if len(curves) else curves
        if rank_row is not None and len(curve):
            avg_total = rank_row.model_total - diff[known.gameweek <= rank_row.gameweek].sum()
            fig = go.Figure()
            fig.add_scatter(x=curve.total_points, y=curve.percentile, mode="lines", name="Sampled managers",
                            line=dict(color=NEUTRAL, width=2),
                            hovertemplate="%{x:,} pts → top %{y:.1f}%<extra></extra>")
            avg_pct = average_percentile(season_sel, avg_total)
            fig.add_scatter(x=[avg_total], y=[avg_pct], mode="markers", name="Average manager",
                            marker=dict(size=11, color=AVERAGE, symbol="diamond", line=dict(color="white", width=2)),
                            hovertemplate="%{x:,.0f} pts → top %{y:.1f}%<extra>Average manager</extra>")
            fig.add_scatter(x=[rank_row.model_total], y=[rank_row.percentile], mode="markers", name="Model team",
                            marker=dict(size=12, color=MODEL, line=dict(color="white", width=2)),
                            error_x=dict(type="data", array=[rank_row.points_spread], color=MODEL, thickness=1.5, width=6),
                            hovertemplate="%{x:,.0f} pts → top %{y:.1f}%<extra>Model team</extra>")
            pad = 3 * rank_row.points_spread
            lo = max(min(avg_total, rank_row.model_total) - pad, curve.total_points.min())
            hi = min(max(avg_total, rank_row.model_total) + pad, curve.total_points.max())
            window = pd.concat([curve[curve.total_points.between(lo, hi)].percentile,
                                pd.Series([rank_row.percentile, avg_pct])])
            top_pct, bottom_pct = window.min() / 1.3, min(window.max() * 1.3, 100)
            fig = style(fig, "Finishing position (top %)", x_title="Season points")
            ticks = [t for t in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100) if top_pct <= t <= bottom_pct]
            fig.update_yaxes(type="log", range=[np.log10(bottom_pct), np.log10(top_pct)],  # better ranks at the top
                             tickvals=ticks, ticktext=[f"{t:g}%" for t in ticks])
            fig.update_xaxes(range=[lo, hi])
            fig.update_layout(hovermode="closest")
            chart(fig)
            st.caption("Grey line: points needed for each finishing position, from the sampled managers. "
                       "The bar on the model's point is its luck range.")
        else:
            st.info("No rank data for this season yet. Run `kedro run --pipeline manager_ranks`, then `app_data`.")

    if strategy == "chips" and len(chip_weeks):
        st.markdown("##### Chips")
        cards = []
        for r in chip_weeks.itertuples():
            needed = "had to play" if not np.isfinite(r.chip_threshold) else f"{r.chip_threshold:.1f}"
            actual = f"{r.chip_actual_gain:+.0f}" + (" (that week)" if r.chip == "wildcard" else "")
            cards.append(
                f'<div class="chip-card"><div class="head"><span class="name">{CHIP_NAMES[r.chip]}</span>'
                f'<span class="gw">GW{r.gameweek}</span></div>'
                f'<div class="row"><span>Predicted gain</span><b>{r.chip_predicted_gain:.1f}</b></div>'
                f'<div class="row"><span>Needed to play</span><b>{needed}</b></div>'
                f'<div class="row"><span>Actual gain</span><b>{actual}</b></div></div>'
            )
        st.html(f'<div class="chips">{"".join(cards)}</div>')
        st.caption("Needed to play: the expected value of holding the chip for the rest of its window. "
                   "Actual gain: points with the chip minus points with that week's normal transfers. A wildcard "
                   "pays off over later weeks too, which the chips' effect above includes.")

    st.markdown("##### Points per gameweek")
    fig = go.Figure()
    fig.add_scatter(x=gws.gameweek, y=gws.model_points, name="Model team", mode="lines+markers",
                    line=dict(color=MODEL, width=2), marker=dict(size=8))
    fig.add_scatter(x=gws.gameweek, y=gws.average_manager_points, name="Average manager", mode="lines+markers",
                    line=dict(color=AVERAGE, width=2), marker=dict(size=8))
    fig.add_scatter(x=gws.gameweek, y=gws.model_predicted_points, name="Model team (predicted)", mode="lines",
                    line=dict(color=NEUTRAL, width=2, dash="dash"))
    chart(style(fig, "Points"))

    st.markdown("##### Gameweek detail")
    gw_sel = st.selectbox("Gameweek", gws.gameweek.tolist()[::-1], format_func=lambda g: f"GW{g}",
                          label_visibility="collapsed", key=f"gw_{season_sel}_{strategy}")
    row = gws[gws.gameweek == gw_sel].iloc[0]
    cards = [("Model team", f"{int(row.model_points)}",
              (f"{signed(row.model_points - row.average_manager_points)} vs average "
               f"({int(row.average_manager_points)})") if pd.notna(row.average_manager_points) else "after any hits"),
             ("Predicted", f"{row.model_predicted_points:.0f}",
              f"captain {esc(row.captain)} scored {int(row.captain_points)}")]
    if pd.notna(row.highest_points):
        cards.append(("Highest manager", f"{int(row.highest_points)}", "best score that week"))
    if uses_transfers and pd.notna(row.get("chip")):
        cards.append(("Chip", CHIP_NAMES[row.chip], f"{int(row.transfers)} transfers"
                      if row.chip in ("wildcard", "free_hit") else "played this week"))
    elif uses_transfers and pd.notna(row.get("transfers")):
        cards.append(("Transfers", f"{int(row.transfers)}",
                      f"−{int(row.hit_points)} pts hit" if row.hit_points else "no hit"))
    kpi_cards(cards)

    gw_pick = picks[picks.gameweek == gw_sel].copy()
    gw_pick["Role"] = np.where(gw_pick.is_captain, "Captain", np.where(gw_pick.is_vice_captain, "Vice-captain",
                               np.where(gw_pick.is_starter, "Starter", "Bench")))
    gw_pick["Counted"] = gw_pick.counted.map({True: "✓", False: ""})
    gw_pick["New"] = gw_pick.get("transferred_in", False)
    gw_pick["New"] = gw_pick["New"].map({True: "IN", False: ""})
    gw_pick["Points scored"] = gw_pick.actual_points * gw_pick.multiplier
    st.dataframe(
        gw_pick.sort_values(["is_starter", "predicted_points"], ascending=[False, False])[
            ["player_name", "New", "position", "team", "Role", "predicted_points", "actual_points", "actual_minutes",
             "Counted", "Points scored"]
        ].rename(columns={"player_name": "Player", "position": "Position", "team": "Team",
                          "predicted_points": "Predicted", "actual_points": "Actual", "actual_minutes": "Minutes"}),
        hide_index=True, width="stretch",
        column_config={"Predicted": st.column_config.NumberColumn(format="%.1f")},
    )
    st.caption("Counted = in the final XI after automatic substitutions (all 15 with a bench boost). "
               "Points scored includes the captain's double (treble with a triple captain)."
               + (" IN = transferred in this week." if uses_transfers else ""))

    with st.expander("All gameweeks as a table"):
        drop = [c for c in gws if c in ("season", "strategy", "free_transfers_next", "bank", "chip_threshold",
                                        "chip_predicted_gain", "chip_actual_gain")
                or c.startswith(("gain_", "actual_gain_"))
                or (c in ("transfers", "hit_points") and not uses_transfers)
                or (c == "chip" and strategy != "chips")]
        table = gws.drop(columns=drop)
        if "chip" in table:
            table = table.assign(chip=table.chip.map(CHIP_NAMES))
        st.dataframe(
            table.rename(columns={"transfers": "Transfers", "hit_points": "Hit", "chip": "Chip", "gameweek": "GW",
                                  "model_points": "Model", "model_predicted_points": "Predicted",
                                  "average_manager_points": "Average", "highest_points": "Highest",
                                  "player_mae": "Avg player error", "captain": "Captain",
                                  "captain_points": "Captain pts", "squad_cost": "Cost (£m)", "formation": "Formation"}),
            hide_index=True, width="stretch",
            column_config={"Predicted": st.column_config.NumberColumn(format="%.0f"),
                           "Avg player error": st.column_config.NumberColumn(format="%.2f")},
        )


def page_seasons() -> None:
    page_head("Backtest", "Season by season",
              "Every season replayed week by week: each week the model only saw data from before that "
              "week's deadline, picked its team, and was scored on what actually happened.")
    strategies = [k for k in STRATEGY_LABELS if k in set(all_gws.strategy)]
    st.session_state.setdefault("rules_choice", strategies[0])
    strategy = st.segmented_control(
        "Rules", strategies, format_func=STRATEGY_LABELS.get, key="rules_choice",
        help="All use the same predictions each week; only how the squad changes differs.") or strategies[0]

    section("All seasons", "How the model does across seasons")
    seasons_overview(strategy)

    seasons = sorted(all_gws.season.unique(), reverse=True)
    section("One season", "Season detail", "Pick a season for its week-by-week results, chips and picks.")
    st.session_state.setdefault("season_choice", seasons[0])
    season_sel = st.segmented_control(
        "Season", seasons, key="season_choice", label_visibility="collapsed",
        format_func=lambda s: f"{s} (so far)" if s == meta["season"] else s) or seasons[0]
    season_detail(season_sel, strategy)


# --------------------------------------------------------------------------
# Page: model (technical)
# --------------------------------------------------------------------------

def _diff(value: float, se: float, digits: int = 3, better: str = "lower") -> str:
    if not np.isfinite(value):
        return "baseline"
    good = value < 0 if better == "lower" else value > 0
    cls = "up" if good else "down"
    return f'<span class="{cls}">{value:+.{digits}f} ± {se:.{digits}f}</span>'


def accuracy_section() -> None:
    summary, weekly = tech["mc_summary"], tech["mc_weekly"]
    section("Player predictions", "Walk-forward accuracy",
            "Every player with a fixture, every week: each week's predictions come from a model trained only on "
            "earlier weeks. Squad points are too noisy to compare models (two models' weekly squad scores differ "
            "by about 12 points a week by chance), so models are compared here, paired week by week.")
    if summary.empty:
        st.info("Run `kedro run --pipeline model_comparison` to compare model variants.")
        return
    overall = summary[summary.scope == "all"].set_index("variant")
    baseline = overall.index[overall.mse_diff.isna()][0]
    variants = [v for v in overall.index if v != baseline]
    current = f"model_{meta['model_num']}"
    focus = current if current in variants else (variants[-1] if variants else baseline)
    f = overall.loc[focus]
    weeks = int(f.weeks)
    kpi_cards([
        ("Squared error per player", f"{f.mse:.3f}", f"{_diff(f.mse_diff, f.mse_diff_se)} vs {esc(baseline)} "
                                                      f"over {weeks} weeks"),
        ("Points of the top 30 picks", f"{f.top30_actual:.2f}",
         f"{_diff(f.top30_actual_diff, f.top30_actual_diff_se, 2, 'higher')} a player vs {esc(baseline)}"),
        ("Error on flagged players", f"{f.flagged_mse:.2f}",
         f"{_diff(f.flagged_mse_diff, f.flagged_mse_diff_se, 2)} (chance of playing below 100%)"),
        ("Bias on flagged players", f"{f.flagged_bias:+.2f}", "predicted minus actual, points a player"),
    ])
    st.caption(f"Showing {esc(focus)} against {esc(baseline)}; ± is one standard error over weeks. "
               "Top 30 picks: the average actual points of the 30 players predicted highest each week, which "
               "is what the team picker relies on.")

    view = overall.reset_index()[["variant", "weeks", "mse", "mse_diff", "mse_diff_se", "top30_actual",
                                   "top30_actual_diff", "top30_actual_diff_se", "flagged_mse", "flagged_bias"]]
    table(view.rename(columns={
        "variant": "Variant", "weeks": "Weeks", "mse": "MSE", "mse_diff": "Δ MSE", "mse_diff_se": "± SE",
        "top30_actual": "Top-30 pts", "top30_actual_diff": "Δ top-30", "top30_actual_diff_se": "± SE ",
        "flagged_mse": "Flagged MSE", "flagged_bias": "Flagged bias"}),
        {"Weeks": "{:.0f}", "MSE": "{:.3f}", "Δ MSE": "{:+.3f}", "± SE": "{:.3f}", "Top-30 pts": "{:.3f}",
         "Δ top-30": "{:+.3f}", "± SE ": "{:.3f}", "Flagged MSE": "{:.3f}", "Flagged bias": "{:+.3f}"})

    by_season = summary[(summary.scope != "all") & summary.variant.isin(variants)]
    if len(by_season):
        left, right = st.columns(2, gap="large")
        for col, metric, title, better in ((left, "mse", "Change in squared error, by season", "lower is better"),
                                           (right, "top30_actual", "Change in top-30 points, by season",
                                            "higher is better")):
            with col:
                st.markdown(f"##### {title}")
                fig = go.Figure()
                for i, v in enumerate(variants):
                    d = by_season[by_season.variant == v]
                    fig.add_scatter(x=d.scope, y=d[f"{metric}_diff"], mode="markers", name=v,
                                    marker=dict(size=10, color=SERIES[i % len(SERIES)], line=dict(color="white", width=2)),
                                    error_y=dict(type="data", array=1.96 * d[f"{metric}_diff_se"],
                                                 color=SERIES[i % len(SERIES)], thickness=1.5, width=5),
                                    hovertemplate="%{x}: %{y:+.3f}<extra>" + v + "</extra>")
                fig.add_hline(y=0, line=dict(color=NEUTRAL, width=1, dash="dot"))
                fig = style(fig, f"vs {baseline} ({better})", height=300, x_title="Season")
                fig.update_layout(hovermode="closest", scattermode="group")
                chart(fig)
        st.caption("Bars are 95% intervals (±1.96 standard errors). An interval that doesn't cross zero is a "
                   "difference unlikely to be chance.")


def calibration_section() -> None:
    section("Player predictions", "Calibration, error by position and injury flags",
            f"From the backtests of model {meta['model_num']}: every player with a fixture, every week replayed.")
    seasons = ["All seasons"] + sorted(all_players.season.unique(), reverse=True)
    st.session_state.setdefault("calib_season", seasons[0])
    choice = st.segmented_control("Seasons", seasons, key="calib_season", label_visibility="collapsed") or seasons[0]
    players = all_players if choice == "All seasons" else all_players[all_players.season == choice]

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("##### Are the predictions calibrated?")
        bins = pd.cut(players.predicted_points, bins=[-10, 1, 2, 3, 4, 5, 6, 8, 30])
        calib = (players.groupby(bins, observed=True)
                 .agg(predicted=("predicted_points", "mean"), actual=("actual_points", "mean"),
                      n=("actual_points", "size")).reset_index(drop=True))
        top = max(calib.predicted.max(), calib.actual.max()) + 0.5
        fig = go.Figure()
        fig.add_scatter(x=[0, top], y=[0, top], mode="lines", name="Perfect calibration",
                        line=dict(color=NEUTRAL, width=1, dash="dot"), hoverinfo="skip")
        fig.add_scatter(x=calib.predicted, y=calib.actual, mode="lines+markers", name="Model",
                        line=dict(color=MODEL, width=2), marker=dict(size=8), customdata=calib.n,
                        hovertemplate="Predicted %{x:.1f} → actual %{y:.1f} (%{customdata:,} player-weeks)<extra></extra>")
        fig = style(fig, "Actual points (avg)", x_title="Predicted points (avg)")
        fig.update_layout(hovermode="closest")
        chart(fig)
        st.caption("Players grouped by predicted points; below the dotted line means the model over-predicts.")
    with right:
        st.markdown("##### Players flagged before the deadline")
        if "chance_of_playing" in players and players.chance_of_playing.notna().any():
            group = pd.cut(players.chance_of_playing, bins=[-1, 0, 50, 75, 99, 100],
                           labels=["0% (out)", "25-50%", "75%", "", "100% (available)"])
            flags = (players.assign(flag=group.astype(str).replace({"": "other", "nan": "no snapshot"}))
                     .groupby("flag", observed=True)
                     .agg(predicted=("predicted_points", "mean"), actual=("actual_points", "mean"),
                          players=("actual_points", "size")).reset_index())
            order = ["100% (available)", "75%", "25-50%", "0% (out)", "no snapshot"]
            flags = flags.set_index("flag").reindex([o for o in order if o in set(flags.flag)]).reset_index()
            fig = go.Figure()
            fig.add_bar(x=flags.flag, y=flags.predicted, name="Predicted", marker=dict(color=MODEL, cornerradius=4),
                        customdata=flags.players, hovertemplate="%{y:.2f} predicted (%{customdata:,} player-weeks)<extra></extra>")
            fig.add_bar(x=flags.flag, y=flags.actual, name="Scored", marker=dict(color=INK_2, cornerradius=4),
                        hovertemplate="%{y:.2f} scored<extra></extra>")
            fig = style(fig, "Points a player (avg)", x_title="FPL's chance of playing, shown before the deadline")
            fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08, hovermode="x unified")
            chart(fig)
            st.caption("Flags come from archived copies of the FPL API taken before each deadline. "
                       + ("The model uses them as a feature." if uses_injury_flags else
                          "This model doesn't use them, so flagged players are over-predicted."))
        else:
            st.info("No injury-flag data in these backtests: run `kedro run --pipeline player_availability`, "
                    "then rebuild with `--params app.rebuild_history=true`.")

    by_pos = (players.assign(error=players.predicted_points - players.actual_points)
              .groupby("position").agg(players=("error", "size"),
                                       mae=("error", lambda e: e.abs().mean()), bias=("error", "mean"),
                                       predicted=("predicted_points", "mean"), actual=("actual_points", "mean"))
              .reindex(POSITIONS).reset_index())
    table(by_pos.rename(columns={"position": "Position", "players": "Player-weeks", "mae": "Mean abs. error",
                                 "bias": "Bias (pred − actual)", "predicted": "Predicted (avg)",
                                 "actual": "Scored (avg)"}),
          {"Player-weeks": "{:,.0f}", "Mean abs. error": "{:.2f}", "Bias (pred − actual)": "{:+.2f}",
           "Predicted (avg)": "{:.2f}", "Scored (avg)": "{:.2f}"})


def strategy_section() -> None:
    summary, gws = tech["sc_summary"], tech["sc_gws"]
    section("Transfers", "Planning transfers over several weeks",
            "Each strategy picks from the same weekly predictions under FPL's rules (no chips), starting each "
            "season from the same squad. One week: transfers that maximise next week's points after hits. "
            "Plan N: one optimisation over the next N gameweeks, with later weeks discounted by 15% each and "
            "free transfers banked where that pays; only this week's transfers are made, then it re-plans.")
    if summary.empty:
        st.info("Run `kedro run --pipeline strategy_comparison` to compare transfer strategies.")
        return
    overall = summary[summary.scope == "all"].set_index("strategy")
    baseline = overall.index[overall.points_diff_se.isna()][0]
    cards = [(baseline, f"{int(overall.loc[baseline].points):,}",
              f"points over {int(overall.loc[baseline].weeks)} weeks · −{int(overall.loc[baseline].hit_points)} in hits")]
    for name, r in overall.drop(index=baseline).iterrows():
        cards.append((name, f"{int(r.points):,}",
                      f"{_diff(r.points_diff_per_week, r.points_diff_se, 2, 'higher')} pts a week vs {esc(baseline)} · "
                      f"−{int(r.hit_points)} in hits"))
    kpi_cards(cards)
    st.caption("± is one standard error from batch means (5-week blocks), since a squad that diverges stays "
               "diverged for weeks.")

    wide = gws.pivot_table(index=["season", "gameweek"], columns="strategy", values="model_points").sort_index()
    others = [s for s in overall.index if s != baseline]
    fig = go.Figure()
    x = [f"{s} GW{g}" for s, g in wide.index]
    for i, name in enumerate(others):
        cum = (wide[name] - wide[baseline]).cumsum()
        fig.add_scatter(x=x, y=cum, mode="lines", name=name, line=dict(color=SERIES[i % len(SERIES)], width=2),
                        hovertemplate="%{x}: %{y:+.0f}<extra>" + name + "</extra>")
    fig.add_hline(y=0, line=dict(color=NEUTRAL, width=1, dash="dot"))
    starts = [i for i, (s, _) in enumerate(wide.index) if i == 0 or wide.index[i - 1][0] != s]
    for i in starts:
        fig.add_vline(x=i, line=dict(color=GRID, width=1))
    fig = style(fig, f"Cumulative points vs {baseline}", height=360, x_title="")
    fig.update_xaxes(tickvals=[x[i] for i in starts], ticktext=[wide.index[i][0] for i in starts])
    st.markdown(f"##### Points gained over {baseline}, all seasons in order")
    chart(fig)

    seasons = summary[summary.scope != "all"]
    gains = seasons.pivot_table(index="scope", columns="strategy", values="points_diff").drop(columns=baseline)
    gains.columns = [f"{c} vs {baseline}" for c in gains.columns]
    hits = seasons.pivot_table(index="scope", columns="strategy", values="hit_points")
    hits.columns = [f"hits: {c}" for c in hits.columns]
    table(gains.join(hits).sort_index(ascending=False).reset_index().rename(columns={"scope": "Season"}),
          {c: "{:+.0f}" for c in gains.columns} | {c: "{:.0f}" for c in hits.columns})


def tracking_section() -> None:
    section("Experiment tracking", "MLflow runs",
            "Every model comparison, strategy comparison and app build is logged to MLflow: settings as "
            "parameters, results as metrics (overall, per season, and week by week as metric steps), and tables "
            "and charts as artifacts, so changes can be compared over time.")
    uri, ui = meta.get("tracking_uri") or "sqlite:///mlflow.db", meta.get("tracking_ui_url")
    st.html(f'<div class="callout">Open the MLflow UI from <code class="cmd">fpl-modelling/</code> with '
            f'<code class="cmd">mlflow ui --backend-store-uri {esc(uri)}</code>'
            + (f', then go to <a href="{esc(ui)}" target="_blank">{esc(ui)}</a>' if ui else "")
            + ". Its compare view charts any metric across runs; the <i>weekly/…</i> metrics plot week by week.</div>")

    TEXT_COLS = {"Run", "Started", "Model", "Commit", "Horizon", "Decay", "Run ID"}
    FORMATS = {"Points": "{:,.0f}", "Hit points": "{:.0f}", "Δ per week": "{:+.2f}", "± SE": "{:.2f}",
               "Δ MSE": "{:+.3f}", "Δ top-30": "{:+.3f}", "Next pick (pred. pts)": "{:.1f}"}

    def runs_table(runs: pd.DataFrame, columns: dict, title: str) -> None:
        st.markdown(f"##### {title}")
        if runs.empty:
            st.caption("No runs logged yet.")
            return
        present = {k: v for k, v in columns.items() if k in runs}
        view = runs[list(present)].rename(columns=present)
        table(view.head(30), {v: FORMATS.get(v, "{:.1f}" if v.endswith("top %") else "{:.3f}") for v in present.values() if v not in TEXT_COLS},
              Started=st.column_config.DatetimeColumn(format="D MMM YYYY, HH:mm"))

    runs_table(tech["runs_models"], {"run_name": "Run", "start_time": "Started", "params.model_num": "Model",
                                     "metrics.mse": "MSE", "metrics.mse_diff": "Δ MSE",
                                     "metrics.top30_actual": "Top-30 pts", "metrics.top30_actual_diff": "Δ top-30",
                                     "tags.git_commit": "Commit", "run_id": "Run ID"},
               "Model comparison runs")
    runs_table(tech["runs_strategies"], {"run_name": "Run", "start_time": "Started", "params.horizon": "Horizon",
                                         "params.decay": "Decay", "metrics.points": "Points",
                                         "metrics.points_diff_per_week": "Δ per week",
                                         "metrics.points_diff_se": "± SE", "metrics.hit_points": "Hit points",
                                         "tags.git_commit": "Commit", "run_id": "Run ID"},
               "Strategy comparison runs")
    builds = tech["runs_builds"]
    cols = {"run_name": "Run", "start_time": "Started", "params.model_num": "Model",
            "metrics.next_pick/predicted_points": "Next pick (pred. pts)"}
    cols |= {c: c.removeprefix("metrics.").replace("/chips/top_percent", " top %")
             for c in sorted(builds.columns, reverse=True) if c.endswith("/chips/top_percent")}
    runs_table(builds, cols | {"tags.git_commit": "Commit"}, "App builds")


def page_model() -> None:
    features = meta.get("features", [])
    page_head("Technical", "How good is the model?",
              f"Model {meta['model_num']}: XGBoost" + (f" on {len(features)} features" if features else "")
              + ", retrained every week on all "
              "earlier gameweeks. This page compares model variants and transfer strategies, with standard errors, "
              "and links to the MLflow runs behind them.")
    accuracy_section()
    calibration_section()
    strategy_section()
    tracking_section()
    if features:
        with st.expander(f"Model {meta['model_num']}'s features"):
            st.markdown("\n".join(f"- `{f}`" for f in features))


# --------------------------------------------------------------------------
# Page: how it works
# --------------------------------------------------------------------------

def page_how() -> None:
    page_head("Method", "How it works", "From raw FPL data to a team, a backtest and an estimated rank.")
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown(
            """
#### 1. Data
Player and fixture data comes from the official FPL API: every player's results for each
gameweek so far this season, plus upcoming fixtures. Past seasons (from 2022-23) come from a
public archive of the same API data, so the model also learns from them. FPL's injury and
suspension flags as shown before each deadline come from archived copies of the API.

#### 2. Features
For each player and gameweek the model sees:
- **Playing time:** minutes this season, average minutes over the last 3 matches, and the
  share of the last 5 matches they started.
- **Availability:** FPL's chance of playing next week (0-100%), as shown before the deadline.
- **Form:** average points over the last 5 matches and recent ICT index.
- **Underlying stats:** expected goals and assists, bonus points score, saves and defensive
  contributions per match over the last 5.
- **Price:** FPL's own valuation, which also captures quality from previous seasons.
- **Team strength:** their team's expected goals for and against per match over the last 6
  gameweeks, and the same for next week's opponent.
- **Popularity:** how many managers own them and how many are transferring them in.
- **Next week:** opponent, home or away, team, position, and whether it's a double gameweek.

It deliberately doesn't use the player's name: that let earlier versions memorise a
player's last score instead of learning from their underlying numbers.

#### 3. Prediction
A gradient-boosted model (XGBoost) is trained on every earlier gameweek, this season and
previous ones, to predict each player's points for the next one. Features are chosen by
replaying seasons week by week and comparing player-level accuracy (see *Technical*).
"""
        )
    with b:
        st.markdown(
            """
#### 4. Team selection
An integer linear program picks the 15-player squad that maximises predicted points for the
starting XI plus a doubled captain, subject to FPL's rules: £100m budget, 2 GK / 5 DEF / 5 MID /
3 FWD, at most 3 players per club, and a valid formation.

#### 5. Transfers and chips
In the backtest the squad changes as a real manager's would, with 4-point hits for extra
transfers. Transfers are planned over the next few gameweeks in one integer program
(squad, XI and captain each week, free transfers banked between weeks); only this week's
transfers are made, and it re-plans the next week. Each week the solver also works out what
each chip would gain:
- **Triple captain:** the captain's predicted points.
- **Bench boost:** the bench's predicted points.
- **Free hit:** the best squad for this week alone, minus the normal pick.
- **Wildcard:** how much better the best squad is than the current one, judged half on
  this week and half on a typical week, since a wildcard's squad is kept.

A chip is played when its gain beats the value of waiting, from an optimal-stopping rule
using the gains seen in earlier weeks and seasons. The *Technical* page compares planning
horizons of one to four weeks.

#### 6. Estimated rank
Every FPL manager's history is public, with their final points and overall rank each season.
A random sample of a few hundred managers maps season points to rank, and the model's total
is placed on that curve. Weeks the model can't predict (GW1) count at the average score.

#### Known limitations
- The team's predicted total runs high: picking the highest predictions favours players the
  model happens to over-rate.
- The recommended team is the best squad from scratch, ignoring your current team and
  chips. Transfers and chips are modelled in the backtest only.
- Fixtures for weeks ahead use the final schedule, so a plan can "know" about a rearranged
  match a little before it was announced.
"""
        )


# --------------------------------------------------------------------------
# Navigation
# --------------------------------------------------------------------------

page = st.navigation(
    [
        st.Page(page_next, title="Next gameweek", icon=":material/sports_soccer:", url_path="next", default=True),
        st.Page(page_seasons, title="Seasons", icon=":material/leaderboard:", url_path="seasons"),
        st.Page(page_model, title="Technical", icon=":material/science:", url_path="technical"),
        st.Page(page_how, title="How it works", icon=":material/menu_book:", url_path="how-it-works"),
    ],
    position="top",
)
page.run()
