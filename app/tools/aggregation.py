"""Explicit grouped and calendar-period aggregation without mutation."""
from collections import defaultdict
from fractions import Fraction
from math import isfinite
import pandas as pd
from pandas.api.types import is_integer_dtype, is_float_dtype, is_bool_dtype, is_datetime64_any_dtype
from app.tools.statistics import select_analysis_column, StatisticalAnalysisError
from app.schemas.aggregation import AggregateRow, AggregationReport


def _float_or_none(value):
    try:
        result = float(value)
    except OverflowError:
        return None
    return result if isfinite(result) else None


def _aggregate(df, key_column, measure_column, frequency):
    keys = select_analysis_column(df, key_column)
    measures = select_analysis_column(df, measure_column)
    if key_column == measure_column:
        raise StatisticalAnalysisError("Choose distinct key and measure columns")
    integer = is_integer_dtype(measures.dtype)
    if is_bool_dtype(measures.dtype) or not (integer or is_float_dtype(measures.dtype)):
        raise StatisticalAnalysisError("Expected real numerical measure")
    if frequency != "category" and not is_datetime64_any_dtype(keys.dtype):
        raise StatisticalAnalysisError("Time series requires an explicitly converted datetime column")
    groups = defaultdict(list)
    excluded = 0
    for key, missing, value, value_missing in zip(keys.tolist(), keys.isna().tolist(), measures.tolist(), measures.isna().tolist()):
        if missing:
            excluded += 1
            continue
        if frequency == "category":
            if type(key) is not str:
                raise StatisticalAnalysisError("Expected text group keys")
        else:
            key = key.strftime({"day":"%Y-%m-%d","month":"%Y-%m","year":"%Y"}[frequency])
        groups[key].append(None if value_missing or (not integer and not isfinite(float(value))) else (int(value) if integer else Fraction(float(value))))
    rows = []
    previous = None
    previous_key = None
    for key, values in sorted(groups.items()):
        valid = [v for v in values if v is not None]
        total = sum(valid) if valid else None
        growth = None
        if frequency != "category" and previous is not None and previous > 0 and total is not None:
            freq = {"day":"D","month":"M","year":"Y"}[frequency]
            if pd.Period(key, freq=freq).ordinal - pd.Period(previous_key, freq=freq).ordinal == 1:
                growth = _float_or_none(Fraction(total-previous, previous)*100)
        rows.append(AggregateRow(key=key,row_count=len(values),valid_count=len(valid),total=total if integer else _float_or_none(total) if total is not None else None,mean=_float_or_none(Fraction(total)/len(valid)) if valid else None,growth_percentage=growth))
        previous, previous_key = total, key
    return AggregationReport(group_column=key_column,measure_column=measure_column,frequency=frequency,row_count=len(df),excluded_key_count=excluded,rows=tuple(rows))


def aggregate_groups(df, group_column, measure_column):
    return _aggregate(df, group_column, measure_column, "category")


def aggregate_time_series(df, date_column, measure_column, *, frequency="month"):
    if type(frequency) is not str or frequency not in ("day","month","year"):
        raise StatisticalAnalysisError("Unsupported calendar frequency")
    return _aggregate(df, date_column, measure_column, frequency)
