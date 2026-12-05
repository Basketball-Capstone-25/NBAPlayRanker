"""Prepare the full five-fold play-type analysis with the same data and code as the API."""

from shutil import copyfile

from domain.baseline_recommendation import BaselineRecommender
from domain.statistical_analysis import ml_stat_analysis as analysis
from infrastructure.model_management.ml_models import DATA_CSV_PATH


def main() -> None:
    tables = BaselineRecommender(str(DATA_CSV_PATH))
    signature = analysis._analysis_signature(tables.team_df, tables.league_df)
    cache = analysis.ANALYSIS_CACHE_PATH
    # Reuse a matching result from the offline data refresh when available.
    if analysis._read_cached_result(cache, 5, 25, signature) is None:
        analysis.compute_ml_analysis(tables.team_df, tables.league_df, force_refresh=True)
    if analysis._read_cached_result(cache, 5, 25, signature) is None:
        raise RuntimeError("The default analysis did not match the packaged play-type data.")
    copyfile(cache, cache.with_name("ml_analysis_default.json"))
    _, packaged = analysis.load_api_analysis_tables(DATA_CSV_PATH)
    if packaged is None:
        raise RuntimeError("The API could not verify the packaged default against the source CSV.")


if __name__ == "__main__":
    main()
