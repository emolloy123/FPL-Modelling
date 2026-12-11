from kedro.pipeline import Pipeline, node

from .player_availability_nodes import archived_availability, current_availability


def create_player_availability_pipeline(**kwargs) -> Pipeline:
    """Past gameweeks' injury and suspension flags, from Wayback Machine snapshots of the FPL API."""
    return Pipeline(
        [
            node(
                func=archived_availability,
                inputs="params:player_availability",
                outputs="player_availability",
                name="archived_availability_node",
            ),
        ]
    )


def create_current_availability_pipeline(**kwargs) -> Pipeline:
    """The upcoming gameweek's flags from the live API (part of ``update_tables``)."""
    return Pipeline(
        [
            node(
                func=current_availability,
                inputs="client",
                outputs="player_availability",
                name="current_availability_node",
            ),
        ]
    )
