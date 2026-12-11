from kedro.pipeline import Pipeline, node

from .load_past_seasons_nodes import load_past_seasons


def create_load_past_seasons_pipeline(**kwargs) -> Pipeline:
    """Load finished seasons from the public archive into the database.

    Runtime params: ``past_seasons`` (e.g. ``--params past_seasons=2025-26``).
    """
    return Pipeline(
        [
            node(
                func=load_past_seasons,
                inputs=["params:past_seasons", "params:past_seasons_source"],
                outputs=["players_hist", "players", "teams", "fixtures"],
                name="load_past_seasons_node",
            ),
        ]
    )
