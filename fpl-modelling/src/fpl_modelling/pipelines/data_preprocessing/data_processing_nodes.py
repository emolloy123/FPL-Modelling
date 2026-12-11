import pandas as pd
import typing as tp 
from .feature_engineering import FeatureEngineeringPipeline
from fpl_modelling.ModelConfig import load_model_config

def filter_players_training_data(players_hist_merged: pd.DataFrame, model_config: tp.Dict, model_num: int):

    minute_threshold = model_config[model_num]['minute_threshold']

    # if its just predicting the second gameweek minute therhosld should be 0
    if players_hist_merged['cumsum_minutes'].max()==0:
        minute_threshold = 0

    return players_hist_merged[players_hist_merged['cumsum_minutes']>minute_threshold]    

def filter_players_prediction_data(players_hist_merged: pd.DataFrame):

    # remove players not playing in next gameweek
    return players_hist_merged[players_hist_merged['next_week_fixture_count']>0]   

# Convenience function
def eng_rolling_avg_features(
    players_hist_merged: pd.DataFrame,
    rolling_features: tp.Optional[tp.Dict],
    player_col: str = "player_id",
    time_col: str = "round"
) -> pd.DataFrame:
    """Generate rolling average features using configurable methods.

    Windows reset each season: player IDs are reassigned between seasons, and
    a summer break isn't "recent form".
    """
    df = players_hist_merged
    if "season" in df.columns:
        df = df.assign(_player_season=df["season"].astype(str) + "-" + df[player_col].astype(str))
        player_col = "_player_season"
    pipeline = FeatureEngineeringPipeline(player_col, time_col, rolling_features)
    return pipeline.fit_transform(df).drop(columns="_player_season", errors="ignore")

def train_test_split_by_gw(model_num: int, df: pd.DataFrame, model_config: tp.Dict, predicting_gameweek: int,
                           season: tp.Optional[str] = None):
    """Split into train (everything before ``predicting_gameweek``) and test (that gameweek).

    ``predicting_gameweek`` is the last gameweek whose data is known; its rows
    predict the following week. With several seasons in ``df``, earlier seasons
    are all training data and the gameweek refers to ``season`` (default: latest).
    Training rows without a target (end of season, before a blank week, or the
    next week not played yet) are dropped.
    """
    pipeline, features = load_model_config(model_config, model_num)

    if "season" in df.columns:
        season = season or df["season"].max()
        in_season = df["season"] == season
        df_test = df[in_season & (df['round'] == predicting_gameweek)]
        df_train = df[(df["season"] < season) | (in_season & (df['round'] < predicting_gameweek))]
    else:
        df_test = df[df['round'] == predicting_gameweek]
        df_train = df[df['round'] < predicting_gameweek]
    df_train = df_train[df_train['next_week_round_points'].notna()]

    X_test = df_test[features]

    X_train = df_train[features]

    y_test = df_test['next_week_round_points']

    y_train = df_train['next_week_round_points']

    return X_train, y_train, X_test, y_test, df_test, df_train