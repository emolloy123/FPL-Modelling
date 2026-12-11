from kedro.pipeline import Pipeline, node

from fpl_modelling.tracking import log_model_comparison

from .model_comparison_nodes import compare_to_baseline, walk_forward_predictions, weekly_metrics


def create_model_comparison_pipeline(**kwargs) -> Pipeline:
    """Walk-forward player-level accuracy of the variants in ``params:model_comparison``."""
    return Pipeline(
        [
            node(
                func=walk_forward_predictions,
                inputs=["players_hist_merged_all", "parameters"],
                outputs="model_comparison_predictions",
                name="walk_forward_predictions_node",
            ),
            node(
                func=weekly_metrics,
                inputs="model_comparison_predictions",
                outputs="model_comparison_weekly",
                name="weekly_metrics_node",
            ),
            node(
                func=compare_to_baseline,
                inputs=["model_comparison_weekly", "parameters"],
                outputs="model_comparison_summary",
                name="compare_to_baseline_node",
            ),
            node(
                func=log_model_comparison,
                inputs=["model_comparison_weekly", "model_comparison_summary", "parameters"],
                outputs="model_comparison_runs",
                name="log_model_comparison_node",
            ),
        ]
    )
