from kedro.pipeline import Pipeline, node

from fpl_modelling.tracking import log_backtests

from .app_data_nodes import build_meta, estimate_ranks, get_events, pick_next_team, player_info, run_backtests


def create_app_data_pipeline(**kwargs) -> Pipeline:
    """Build the Streamlit app's data from the database.

    Run ``update_tables`` first for fresh data, and ``manager_ranks`` for the
    points-to-rank data behind the estimated finishing ranks.

    Runtime params: ``model_num``, ``app.rebuild_history``, ``app.transfer_horizon``.
    """
    return Pipeline(
        [
            node(get_events, inputs=None, outputs=["app_events", "app_total_players"], name="get_events_node"),
            node(player_info, inputs=["players", "teams"], outputs="app_player_info", name="player_info_node"),
            node(
                pick_next_team,
                inputs=["players_hist_merged_all", "app_events", "app_player_info", "parameters"],
                outputs=["app_next_pick", "app_next_pick_summary"],
                name="pick_next_team_node",
            ),
            node(
                run_backtests,
                inputs=["players_hist_merged_all", "team_fixtures_all", "app_events", "parameters"],
                outputs=["app_backtest_gameweeks", "app_backtest_picks", "app_backtest_players"],
                name="run_backtests_node",
            ),
            node(
                estimate_ranks,
                inputs=["app_backtest_gameweeks", "manager_rank_samples", "app_events", "app_total_players", "parameters"],
                outputs=["app_season_ranks", "app_rank_curves"],
                name="estimate_ranks_node",
            ),
            node(
                build_meta,
                inputs=["players_hist_merged_all", "app_events", "app_next_pick_summary", "parameters"],
                outputs="app_meta",
                name="build_meta_node",
            ),
            node(
                log_backtests,
                inputs=["app_backtest_gameweeks", "app_season_ranks", "app_meta", "parameters"],
                outputs="app_backtest_runs",
                name="log_backtests_node",
            ),
        ]
    )
