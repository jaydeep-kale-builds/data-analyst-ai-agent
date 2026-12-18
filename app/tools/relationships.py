"""Non-mutating IQR and Pearson analytical tools."""
import math
from fractions import Fraction
import numpy as np
from pandas.api.types import is_bool_dtype, is_integer_dtype, is_float_dtype
from app.tools.statistics import select_analysis_column, StatisticalAnalysisError
from app.schemas.relationships import OutlierSummary, CorrelationSummary

def _observations(df, column):
    s = select_analysis_column(df, column)
    if is_bool_dtype(s.dtype) or not (is_integer_dtype(s.dtype) or is_float_dtype(s.dtype)):
        raise StatisticalAnalysisError("Real numerical dtype required")
    if getattr(s.dtype, "itemsize", 8)>8:
        raise StatisticalAnalysisError("Numerical storage wider than 64 bits unsupported")
    integer = is_integer_dtype(s.dtype)
    return [None if missing else int(v) if integer else float(v) if math.isfinite(float(v)) else None for v, missing in zip(s, s.isna())]

def detect_iqr_outliers(df, column, *, multiplier=1.5):
    if type(multiplier) not in (int,float) or not 0<multiplier<=100:
        raise StatisticalAnalysisError("Multiplier must be in (0, 100]")
    obs = _observations(df,column)
    ordered = sorted(v for v in obs if v is not None)
    n = len(ordered)
    base = dict(column=column,row_count=len(obs),valid_count=n,excluded_count=len(obs)-n,multiplier=float(multiplier))
    if n<4:
        return OutlierSummary(**base,status="insufficient_observations")
    def quartile(k):
        i, rem = divmod((n-1)*k,4)
        a = Fraction(ordered[i])
        return a if not rem else a+(Fraction(ordered[i+1])-a)*rem/4
    q1,q3 = quartile(1),quartile(3)
    spread = (q3-q1)*Fraction(float(multiplier))
    low,high = q1-spread,q3+spread
    try:
        lo,hi = float(low),float(high)
    except OverflowError:
        return OutlierSummary(**base,status="unrepresentable_fences")
    if not math.isfinite(lo) or not math.isfinite(hi):
        return OutlierSummary(**base,status="unrepresentable_fences")
    positions = tuple(i for i,v in enumerate(obs) if v is not None and (v<low or v>high))
    return OutlierSummary(**base,status="available",lower_fence=lo,upper_fence=hi,positions=positions)

def pearson_correlation(df,left,right):
    if type(left) is not str or type(right) is not str or left==right:
        raise StatisticalAnalysisError("Two distinct columns required")
    a,b = _observations(df,left),_observations(df,right)
    pairs = [(x,y) for x,y in zip(a,b) if x is not None and y is not None]
    n=len(pairs)
    base=dict(left=left,right=right,row_count=len(a),paired_count=n,excluded_count=len(a)-n)
    if n<3:
        return CorrelationSummary(**base,status="insufficient_observations")
    def scaled(values):
        lo,hi = min(values),max(values)
        if lo==hi: return None
        origin=Fraction(lo)
        span=Fraction(hi)-origin
        return np.array([float((Fraction(v)-origin)/span) for v in values])
    x,y = (scaled(v) for v in zip(*pairs))
    if x is None or y is None:
        return CorrelationSummary(**base,status="constant_column")
    x,y=x-x.mean(),y-y.mean()
    denominator=float(np.linalg.norm(x)*np.linalg.norm(y))
    if not denominator:
        return CorrelationSummary(**base,status="numerical_failure")
    r=float(np.dot(x,y))/denominator
    if not math.isfinite(r) or abs(r)>1+1e-12:
        return CorrelationSummary(**base,status="numerical_failure")
    return CorrelationSummary(**base,status="available",coefficient=max(-1.,min(1.,r)))
