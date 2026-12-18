"""Coordinate existing analytical tools without modifying the source."""
from itertools import combinations
import re
import pandas as pd
from pandas.api.types import is_bool_dtype, is_integer_dtype, is_float_dtype, is_datetime64_any_dtype
from app.schemas.eda import EDAConfig, EDAReport, AnalysisNotice
from app.services.data_quality_service import assess_data_quality
from app.tools.statistics import summarize_numerical, summarize_categorical, StatisticalAnalysisError
from app.tools.relationships import detect_iqr_outliers, pearson_correlation
from app.tools.aggregation import aggregate_groups, aggregate_time_series


def analyze_dataset(df: pd.DataFrame, *, config: EDAConfig | None = None) -> EDAReport:
    if type(df) is not pd.DataFrame:
        raise StatisticalAnalysisError("Expected exact DataFrame")
    if config is not None and type(config) is not EDAConfig:
        raise StatisticalAnalysisError("Expected EDAConfig")
    config = EDAConfig.model_validate(config) if config is not None else EDAConfig()
    quality = assess_data_quality(df)
    if not quality.has_full_assessment:
        return EDAReport(config=config, quality=quality)
    numeric, categorical, notices = [], [], []
    def notice(column, reason):
        notices.append(AnalysisNotice(column=column, reason=reason))
    for column in df.columns:
        s = df[column]
        dtype = s.dtype
        identifier = bool(re.search(r"(?:^|[^a-z0-9])(?:id|identifier)(?:$|[^a-z0-9])", column.lower()))
        if is_datetime64_any_dtype(dtype):
            notice(column, "datetime_requires_request")
        elif not is_bool_dtype(dtype) and (is_integer_dtype(dtype) or is_float_dtype(dtype)):
            if config.numerical_columns is None:
                if identifier:
                    notice(column, "identifier_heuristic")
                elif getattr(dtype, "itemsize", 8)>8:
                    notice(column, "unsupported_dtype")
                elif len(numeric)<config.max_columns:
                    numeric.append(column)
                else:
                    notice(column, "column_limit")
        elif config.categorical_columns is None:
            if identifier:
                notice(column, "identifier_heuristic")
            elif all(type(v) is str for v in s.dropna().tolist()) and not is_bool_dtype(dtype):
                if len(categorical)<config.max_columns:
                    categorical.append(column)
                else:
                    notice(column, "column_limit")
            else:
                notice(column, "mixed_categories")
    if config.numerical_columns is not None:
        numeric = list(config.numerical_columns)
    if config.categorical_columns is not None:
        categorical = list(config.categorical_columns)
    summaries = tuple(summarize_numerical(df,c) for c in numeric)
    categories = tuple(summarize_categorical(df,c,top_n=config.top_n) for c in categorical)
    outliers = tuple(detect_iqr_outliers(df,c) for c in numeric) if config.include_outliers else ()
    correlations = tuple(pearson_correlation(df,a,b) for a,b in combinations(numeric,2)) if config.include_correlations else ()
    aggregations = tuple(aggregate_groups(df,r.key,r.measure) if r.frequency=="category" else aggregate_time_series(df,r.key,r.measure,frequency=r.frequency) for r in config.aggregations)
    return EDAReport(config=config,quality=quality,numerical=summaries,categorical=categories,outliers=outliers,correlations=correlations,aggregations=aggregations,notices=tuple(notices))
