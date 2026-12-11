from kedro.pipeline import Pipeline, node

from fpl_modelling.tracking import log_strategy_comparison

from .strategy_comparison_nodes import run_strategy_backtests, summarise_strategies


def create_strategy_comparison_pipeline(**kwargs) -> Pipeline:
    """Backtest the transfer strategies in ``params:strategy_comparison`` side by side."""
    return Pipeline(
        [
            node(
                func=run_strategy_backtests,
                inputs=["players_hist_merged_all", "team_fixtures_all", "parameters"],
                outputs="strategy_comparison_gameweeks",
                name="run_strategy_backtests_node",
            ),
            node(
                func=summarise_strategies,
                inputs=["strategy_comparison_gameweeks", "parameters"],
                outputs="strategy_comparison_summary",
                name="summarise_strategies_node",
            ),
            node(
                func=log_strategy_comparison,
                inputs=["strategy_comparison_gameweeks", "strategy_comparison_summary", "parameters"],
                outputs="strategy_comparison_runs",
                name="log_strategy_comparison_node",
            ),
        ]
    )
