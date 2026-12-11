from kedro.pipeline import Pipeline, node

from .manager_ranks_nodes import sample_manager_ranks


def create_manager_ranks_pipeline(**kwargs) -> Pipeline:
    """Sample managers' public histories to map season points to overall rank."""
    return Pipeline(
        [
            node(
                func=sample_manager_ranks,
                inputs="params:manager_ranks",
                outputs="manager_rank_samples",
                name="sample_manager_ranks_node",
            ),
        ]
    )
