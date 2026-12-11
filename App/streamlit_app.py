"""FPL Predictor app: next gameweek's recommended team and how the model has performed.

The app only reads files produced by the build step; it does no modelling itself.
Build them (from the fpl-modelling directory) with:

    python -m fpl_modelling.app_data --refresh

Run the app from the repo root with:

    streamlit run App/streamlit_app.py
"""

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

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

# Chart colours (validated categorical slots 1-2, diverging poles, neutral ink).
MODEL = "#2a78d6"
AVERAGE = "#eb6834"
NEUTRAL = "#898781"
POSITIVE, NEGATIVE = "#2a78d6", "#e34948"
GRID = "rgba(128,128,128,0.15)"

POSITIONS = ["Goalkeeper", "Defender", "Midfielder", "Forward"]


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

@st.cache_data
def load_data(_mtime: float):
    meta = json.loads((DATA_DIR / "meta.json").read_text())
    return (
        meta,
        pd.read_parquet(DATA_DIR / "next_pick.parquet"),
        pd.read_parquet(DATA_DIR / "backtest_gameweeks.parquet"),
        pd.read_parquet(DATA_DIR / "backtest_picks.parquet"),
        pd.read_parquet(DATA_DIR / "backtest_players.parquet"),
    )


def run_build():
    env = {**os.environ, "KEDRO_DISABLE_TELEMETRY": "1"}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(PROJECT_DIR / "src"), env.get("PYTHONPATH")]))
    return subprocess.run(
        [sys.executable, "-m", "fpl_modelling.app_data", "--refresh"],
        cwd=PROJECT_DIR, env=env, capture_output=True, text=True,
    )


def fmt_time(iso: str) -> str:
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).strftime("%a %d %b, %H:%M UTC")


def style(fig: go.Figure, y_title: str, height: int = 360) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=10, b=10),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        xaxis=dict(title="Gameweek", dtick=1, showgrid=False),
        yaxis=dict(title=y_title, gridcolor=GRID, zeroline=False),
    )
    return fig


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------

with st.sidebar:
    st.header("⚽ FPL Predictor")
    if PROJECT_DIR is not None:
        st.caption("Pull the latest FPL data, retrain and pick again. Takes about 30 seconds.")
        if st.button("Refresh data & predictions", width="stretch"):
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
        "`python -m fpl_modelling.app_data --refresh`\n\n"
        "or use **Refresh** in the sidebar."
    )
    st.stop()

meta, pick, gws, picks, players = load_data((DATA_DIR / "meta.json").stat().st_mtime)

with st.sidebar:
    st.divider()
    st.caption(
        f"Season {meta['season']} · model {meta['model_num']}  \n"
        f"Built {fmt_time(meta['built_at'])}"
    )

st.title(f"Gameweek {meta['next_gameweek']} pick")
st.caption(f"Deadline {fmt_time(meta['deadline'])}")

tab_pick, tab_perf, tab_how = st.tabs(["Recommended team", "Model performance", "How it works"])


# --------------------------------------------------------------------------
# Recommended team
# --------------------------------------------------------------------------

def player_card(p: pd.Series):
    armband = " (C)" if p.is_captain else " (VC)" if p.is_vice_captain else ""
    venue = "H" if p.is_home == 1 else "A"
    flag = ""
    if p.status != "a":
        chance = f"{int(p.chance_of_playing)}%" if pd.notna(p.chance_of_playing) else "doubtful"
        flag = f"  \n⚠️ {chance}"
    with st.container(border=True):
        st.markdown(
            f"**{p.web_name}{armband}**  \n"
            f"{p.team_short} · vs {p.opponent} ({venue}) · £{p.price:.1f}m  \n"
            f"Predicted **{p.predicted_points:.1f}** pts{flag}"
        )


with tab_pick:
    if meta["data_includes_unfinished_gameweek"]:
        st.warning(
            f"Built before gameweek {meta['next_gameweek'] - 1} finished, so the latest results "
            "are incomplete. Refresh once it's over for a better pick."
        )

    bench_total = pick.loc[~pick.is_starter, "predicted_points"].sum()
    c1, c2, c3, c4 = st.columns([1, 1, 0.8, 1.6])
    c1.metric("Predicted points", f"{meta['predicted_points']:.0f}", help="Starting XI plus the captain's points doubled.")
    c2.metric("Squad cost", f"£{meta['squad_cost']:.1f}m", help=f"£{100 - meta['squad_cost']:.1f}m left in the bank.")
    c3.metric("Formation", meta["formation"])
    c4.metric("Captain", pick.loc[pick.is_captain, "web_name"].iloc[0])

    flagged = pick[pick.status != "a"]
    if not flagged.empty:
        st.warning(
            "Availability doubts (the model doesn't use injury news): "
            + "; ".join(f"**{r.web_name}**: {r.news or 'flagged'}" for r in flagged.itertuples())
        )

    starters = pick[pick.is_starter]
    for pos in POSITIONS:
        row = starters[starters.position == pos].sort_values("predicted_points", ascending=False)
        # Spacer columns either side keep each row centred, like players on a pitch.
        pad = max((5 - len(row)) / 2, 0.01)
        cols = st.columns([pad, *[1] * len(row), pad])
        for i, (_, p) in enumerate(row.iterrows()):
            with cols[i + 1]:
                player_card(p)

    st.markdown(f"**Bench** · {bench_total:.1f} predicted pts")
    bench = pick[~pick.is_starter].copy()
    bench["gk"] = bench.position == "Goalkeeper"
    bench = bench.sort_values(["gk", "predicted_points"], ascending=[False, False])
    cols = st.columns(5)
    for i, (_, p) in enumerate(bench.iterrows()):
        with cols[i]:
            player_card(p)

    with st.expander("Full squad table"):
        st.dataframe(
            pick.assign(
                role=lambda d: d.is_starter.map({True: "Starter", False: "Bench"}),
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
# Model performance
# --------------------------------------------------------------------------

with tab_perf:
    seasons = sorted(gws.season.unique(), reverse=True)
    season_sel = st.radio(
        "Season", seasons, horizontal=True,
        format_func=lambda s: f"{s} (so far)" if s == meta["season"] else f"{s} (full season)",
    )
    gws = gws[gws.season == season_sel].sort_values("gameweek")
    picks = picks[picks.season == season_sel]
    players = players[players.season == season_sel]
    is_current = season_sel == meta["season"]

    STRATEGY_LABELS = {"transfers": "Real FPL rules (transfers cost points)",
                       "free_rebuild": "New squad every week (no transfer costs)"}
    if "strategy" in gws.columns:
        options = [k for k in STRATEGY_LABELS if k in set(gws.strategy)]
        strategy = st.radio("Rules", options, horizontal=True, format_func=STRATEGY_LABELS.get,
                            help="Both use the same predictions each week; only how the squad changes differs.")
        gws = gws[gws.strategy == strategy]
        picks = picks[picks.strategy == strategy]
    else:  # data built before transfer rules existed
        strategy = "free_rebuild"

    earlier = [s for s in meta.get("training_seasons", []) if s < season_sel]
    trained_on = (f"all of {', '.join(earlier)} plus " if earlier else "")
    st.markdown(
        f"{'Each week' if is_current else f'Replaying {season_sel}: each week'} from GW{int(gws.gameweek.min())} "
        f"to GW{int(gws.gameweek.max())}, the model was trained on {trained_on}"
        f"{'this' if is_current else 'that'} season's earlier gameweeks only, picked a team, and was scored on "
        "what actually happened. It never sees later weeks or later seasons."
    )
    if strategy == "transfers":
        st.info(
            "Plays the season as a manager would: a free squad in the first week, then one free "
            "transfer a week (unused ones bank, up to 5), 4 points off for each extra transfer, and "
            "selling prices that keep only half of any price rise. No chips (wildcard, free hit, "
            "bench boost, triple captain) are used, while the average manager's score includes them.",
            icon="ℹ️",
        )
    else:
        st.info(
            "Picks a brand-new squad every week with no transfer costs, which a real manager can't "
            "do. Treat it as a measure of how well the model ranks players, not as a season score "
            "you could have achieved. Switch to *Real FPL rules* for that.",
            icon="ℹ️",
        )

    # Compare with the average only over weeks where it's known.
    known = gws[gws.average_manager_points.notna()]
    diff = known.model_points - known.average_manager_points
    over = (gws.model_predicted_points - gws.model_points).mean()
    span = f"GW{int(known.gameweek.min())}-{int(known.gameweek.max())}" if len(known) else ""
    m1, m2, m3, m4 = st.columns(4)
    if len(known):
        m1.metric(f"Model team points {span}", int(known.model_points.sum()),
                  f"{int(diff.sum()):+d} vs average manager")
        m2.metric("Weeks beating the average", f"{int((diff > 0).sum())} of {len(known)}")
    else:
        m1.metric(f"Model team points GW{int(gws.gameweek.min())}-{int(gws.gameweek.max())}",
                  int(gws.model_points.sum()))
        m2.metric("Points per week", f"{gws.model_points.mean():.1f}")
    m3.metric("Avg error per player", f"{gws.player_mae.mean():.2f} pts",
              help="Mean absolute difference between predicted and actual points, across every player.")
    m4.metric("Team over-prediction", f"{int(round(over)):+d} pts/week",
              help="How far the team's predicted points exceeded what it actually scored, on average.")
    if not len(known):
        st.caption(f"The average manager score for {season_sel} isn't available, so there's no comparison.")
    elif len(known) < len(gws):
        st.caption(f"The average manager score isn't recorded for {len(gws) - len(known)} gameweek(s), "
                   "so the comparison covers the rest.")

    st.subheader("Points per gameweek")
    fig = go.Figure()
    fig.add_scatter(x=gws.gameweek, y=gws.model_points, name="Model team (actual)", mode="lines+markers",
                    line=dict(color=MODEL, width=2), marker=dict(size=8))
    fig.add_scatter(x=gws.gameweek, y=gws.average_manager_points, name="Average manager", mode="lines+markers",
                    line=dict(color=AVERAGE, width=2), marker=dict(size=8))
    fig.add_scatter(x=gws.gameweek, y=gws.model_predicted_points, name="Model team (predicted)", mode="lines",
                    line=dict(color=NEUTRAL, width=2, dash="dash"))
    st.plotly_chart(style(fig, "Points"))

    left, right = st.columns(2)
    with left:
        st.subheader("Weekly margin over the average")
        fig = go.Figure(go.Bar(
            x=known.gameweek, y=diff, marker_color=[POSITIVE if d >= 0 else NEGATIVE for d in diff],
            hovertemplate="GW%{x}: %{y:+d} pts<extra></extra>",
        ))
        fig.update_traces(marker_cornerradius=4)
        st.plotly_chart(style(fig, "Points vs average", 300).update_layout(hovermode="closest"))
        st.caption(f"Cumulative: {int(diff.sum()):+d} points.")

    with right:
        st.subheader("Are the predictions calibrated?")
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
                        hovertemplate="Predicted %{x:.1f} → actual %{y:.1f} (%{customdata} players)<extra></extra>")
        fig = style(fig, "Actual points (avg)", 300)
        fig.update_layout(hovermode="closest", xaxis=dict(title="Predicted points (avg)", dtick=None))
        st.plotly_chart(fig)
        st.caption("Players grouped by predicted points. Below the dotted line means the model over-predicts.")

    st.subheader("Gameweek detail")
    gw_sel = st.selectbox("Gameweek", gws.gameweek.tolist()[::-1], format_func=lambda g: f"GW{g}")
    row = gws[gws.gameweek == gw_sel].iloc[0]
    d1, d2, d3, d4 = st.columns(4)
    vs_avg = (f"{int(row.model_points - row.average_manager_points):+d} vs average"
              if pd.notna(row.average_manager_points) else None)
    d1.metric("Model team", int(row.model_points), vs_avg,
              help="After any transfer hits." if strategy == "transfers" else None)
    d2.metric("Predicted", f"{row.model_predicted_points:.0f}")
    if pd.notna(row.highest_points):
        d3.metric("Highest manager score", int(row.highest_points))
    elif pd.notna(row.average_manager_points):
        d3.metric("Average manager score", int(row.average_manager_points))
    if strategy == "transfers" and pd.notna(row.get("transfers")):
        hit = int(row.hit_points)
        d4.metric("Transfers", int(row.transfers), f"-{hit} pts" if hit else "no hit",
                  delta_color="inverse" if hit else "off")

    gw_pick = picks[picks.gameweek == gw_sel].copy()
    gw_pick["Role"] = gw_pick.apply(
        lambda r: ("Captain" if r.is_captain else "Vice-captain" if r.is_vice_captain else "Starter")
        if r.is_starter else "Bench", axis=1)
    gw_pick["Counted"] = gw_pick.counted.map({True: "✓", False: ""})
    gw_pick["New"] = gw_pick.get("transferred_in", False)
    gw_pick["New"] = gw_pick["New"].map({True: "IN", False: ""})
    gw_pick["Points scored"] = gw_pick.actual_points * gw_pick.multiplier
    st.dataframe(
        gw_pick.sort_values(["is_starter", "predicted_points"], ascending=[False, False])[
            ["player_name", "New", "position", "team", "Role", "predicted_points", "actual_points", "actual_minutes", "Counted", "Points scored"]
        ].rename(columns={"player_name": "Player", "position": "Position", "team": "Team",
                          "predicted_points": "Predicted", "actual_points": "Actual", "actual_minutes": "Minutes"}),
        hide_index=True, width="stretch",
        column_config={"Predicted": st.column_config.NumberColumn(format="%.1f")},
    )
    st.caption("Counted = in the final XI after automatic substitutions. Points scored includes the captain's double. "
               + ("IN = transferred in this week." if strategy == "transfers" else ""))

    with st.expander("All gameweeks as a table"):
        st.dataframe(
            gws.drop(columns=[c for c in ("season", "strategy", "free_transfers_next", "bank") if c in gws]
                     + ([] if strategy == "transfers" else ["transfers", "hit_points"])).rename(columns={"transfers": "Transfers", "hit_points": "Hit","gameweek": "GW", "model_points": "Model", "model_predicted_points": "Predicted",
                                "average_manager_points": "Average", "highest_points": "Highest",
                                "player_mae": "Avg player error", "captain": "Captain",
                                "captain_points": "Captain pts", "squad_cost": "Cost (£m)", "formation": "Formation"}),
            hide_index=True, width="stretch",
            column_config={"Predicted": st.column_config.NumberColumn(format="%.0f"),
                           "Avg player error": st.column_config.NumberColumn(format="%.2f")},
        )


# --------------------------------------------------------------------------
# How it works
# --------------------------------------------------------------------------

with tab_how:
    st.markdown(
        """
**1. Data.** Player and fixture data comes from the official FPL API: every player's
results for each gameweek so far this season, plus upcoming fixtures. Past seasons (from
2022-23) come from a public archive of the same API data, so the model also learns from them.

**2. Features.** For each player and gameweek the model sees:
- *Playing time:* minutes this season, average minutes over the last 3 matches, and the
  share of the last 5 matches they started.
- *Form:* average points over the last 5 matches and recent ICT index.
- *Underlying stats:* expected goals and assists, bonus points score, saves and defensive
  contributions per match over the last 5.
- *Price:* FPL's own valuation, which also captures quality from previous seasons.
- *Team strength:* their team's expected goals for and against per match over the last 6
  gameweeks, and the same for next week's opponent.
- *Popularity:* how many managers own them and how many are transferring them in.
- *Next week:* opponent, home or away, team, position, and whether it's a double gameweek.

It deliberately doesn't use the player's name: that let earlier versions memorise a
player's last score instead of learning from their underlying numbers.

**3. Prediction.** A gradient-boosted model (XGBoost) is trained on every earlier
gameweek, this season and previous ones, to predict each player's points for the next one.
The features were chosen by replaying four seasons week by week: price, underlying stats and
team strength made player predictions measurably more accurate. Their effect on team points
is too small to separate from luck in a backtest of this length.

**4. Team selection.** An integer linear program picks the 15-player squad that
maximises predicted points for the starting XI plus a doubled captain, subject to FPL's
rules: £100m budget, 2 GK / 5 DEF / 5 MID / 3 FWD, at most 3 players per club, and a
valid formation.

**Known limitations**
- The team's predicted total runs a little high: picking the highest predictions favours
  players the model happens to over-rate (see *Model performance*).
- The model doesn't read injury news. Players FPL flags as doubtful are highlighted, but
  not excluded.
- The recommended team is the best squad from scratch, ignoring your current team. The
  backtest under *Real FPL rules* does model transfers: each week it makes whichever
  transfers maximise next week's predicted points after any 4-point hits.
- Transfers are chosen one week at a time, so they chase week-to-week swings in the
  predictions (e.g. selling a premium player for one week and buying him back).
"""
    )
