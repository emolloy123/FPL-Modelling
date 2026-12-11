"""Project pipelines."""

from kedro.framework.project import find_pipelines
from kedro.pipeline import Pipeline
from fpl_modelling.pipelines.data_engineering.create_players_teams_pos_table_pipeline import create_players_teams_pos_table_pipeline
from fpl_modelling.pipelines.optimisation.pick_team_pipelines import (
    create_pick_optimal_team_pipeline, 
    create_pick_most_selected_team_pipeline
)
from fpl_modelling.pipelines.data_engineering.create_player_gw_hist_table_pipeline import create_player_gw_hist_table_pipeline
from fpl_modelling.pipelines.data_engineering.get_team_pipeline import create_get_team_pipeline
from fpl_modelling.pipelines.model_training.train_model_pipeline import create_train_model_pipeline
from fpl_modelling.pipelines.data_preprocessing.data_preprocessing_pipeline import create_data_preprocessing_pipeline

from fpl_modelling.pipelines.data_engineering.create_fixtures_table_pipeline import create_fixtures_table_pipeline
from fpl_modelling.pipelines.model_prediction.gameweek_prediction_pipeline import create_gameweek_prediction_pipeline 
from fpl_modelling.pipelines.model_evaluation.eval_model_hist_pipeline import create_eval_model_hist_pipeline
from fpl_modelling.pipelines.model_evaluation.eval_model_one_gw_pipeline import create_eval_model_one_gw_pipeline
from fpl_modelling.pipelines.model_evaluation.model_comparison_pipeline import create_model_comparison_pipeline
from fpl_modelling.pipelines.strategy_comparison.strategy_comparison_pipeline import create_strategy_comparison_pipeline
from fpl_modelling.pipelines.data_engineering.load_past_seasons_pipeline import create_load_past_seasons_pipeline
from fpl_modelling.pipelines.app.app_data_pipeline import create_app_data_pipeline
from fpl_modelling.pipelines.data_engineering.manager_ranks_pipeline import create_manager_ranks_pipeline
from fpl_modelling.pipelines.data_engineering.player_availability_pipeline import (
    create_current_availability_pipeline,
    create_player_availability_pipeline,
)

def register_pipelines() -> dict[str, Pipeline]:
    """Register the project's pipelines.

    Returns:
        A mapping from pipeline names to ``Pipeline`` objects.
    """

    data_preprocessing_pipeline = create_data_preprocessing_pipeline()

    players_teams_pos_table_pipeline = create_players_teams_pos_table_pipeline()

    pick_optimal_team_pipeline = create_pick_optimal_team_pipeline()

    pick_most_selected_team_pipeline = create_pick_most_selected_team_pipeline()
 
    player_gw_hist_table_pipeline = create_player_gw_hist_table_pipeline()

    get_team_pipeline = create_get_team_pipeline()


    train_model_pipeline = create_train_model_pipeline()
 
    fixtures_table_pipeline = create_fixtures_table_pipeline()

    gameweek_prediction_pipeline = create_gameweek_prediction_pipeline()
    eval_model_hist_pipeline = create_eval_model_hist_pipeline()
    eval_model_one_gw_pipeline = create_eval_model_one_gw_pipeline()
    return {
        # UPDATING TABLES
        "create_players_teams_pos_tables": players_teams_pos_table_pipeline,
        "create_player_gw_hist_table": player_gw_hist_table_pipeline,
        "create_fixtures_table": fixtures_table_pipeline,
        
        # Update all tables at once
        "update_tables": players_teams_pos_table_pipeline + player_gw_hist_table_pipeline + fixtures_table_pipeline
                         + create_current_availability_pipeline(),

        # Past gameweeks' injury/suspension flags from Wayback Machine snapshots (cached per gameweek)
        "player_availability": create_player_availability_pipeline(),

        # Finished seasons from the public archive. RUNTIME PARAMS: past_seasons
        "load_past_seasons": create_load_past_seasons_pipeline(),

        # Points-to-rank data from a sample of managers' public histories
        "manager_ranks": create_manager_ranks_pipeline(),

        # STREAMLIT APP: next pick + backtests with transfers and chips. RUNTIME PARAMS: model_num, app.rebuild_history
        "app_data": create_app_data_pipeline(),

        # MODEL TRAINING
        "train_model": data_preprocessing_pipeline+ train_model_pipeline, #RUNTIME PARAMS: model_num, predicting_gameweek

        # MODEL PREDICTION
        "pick_optimal_team": pick_optimal_team_pipeline,
        "gameweek_prediction": data_preprocessing_pipeline + train_model_pipeline + gameweek_prediction_pipeline, #+ pick_optimal_team_pipeline, # RUNTIME PARAMS: model_num, predicting_gameweek 

        # MODEL EVALUATION
        # "eval_model": eval_model_hist_pipeline,
        "eval_model": data_preprocessing_pipeline + train_model_pipeline + gameweek_prediction_pipeline + eval_model_one_gw_pipeline,
        "eval_model_hist": eval_model_hist_pipeline,

        # Walk-forward player-level accuracy of model variants. RUNTIME PARAMS: model_comparison
        "model_comparison": create_model_comparison_pipeline(),

        # Transfer strategies (e.g. one week vs planned over several) backtested side by side
        "strategy_comparison": create_strategy_comparison_pipeline(),

        # ARCHIVE
        "pick_most_selected_team": pick_most_selected_team_pipeline,
        "get_team": get_team_pipeline,

    }
