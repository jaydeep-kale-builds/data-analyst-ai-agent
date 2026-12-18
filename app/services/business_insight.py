from fractions import Fraction
from app.schemas.business_insight import BusinessInsightReport, BusinessInsight, InsightEvidence
from app.services.dataset_session import DatasetSession, SessionError
from app.services.data_quality_service import assess_data_quality
from app.tools.aggregation import aggregate_groups
from app.tools.relationships import detect_iqr_outliers
import pandas as pd


def generate_business_insights(session, *, group_column=None, measure_column=None,
                               concentration_threshold=50, disparity_threshold=2):
    """Generate descriptive findings from a trusted local session, without inference calls."""
    if type(session) is not DatasetSession:
        raise TypeError('Expected DatasetSession')
    for value, low, high in ((concentration_threshold, 0, 100), (disparity_threshold, 1, 1000)):
        if type(value) not in (int, float) or not low < value <= high:
            raise ValueError('Invalid threshold')
    if (group_column is None) != (measure_column is None):
        raise ValueError('Supply both grouping and measure columns')
    snap = session.snapshot()
    df = snap.dataframe
    n = len(df)
    findings = []
    caveat = 'Descriptive observations only; no causal or future performance inference.'
    def ev(metric, columns, value, unit, observed, source, group=None):
        return InsightEvidence(evidence_id=metric, source=source, metric=metric,
            columns=columns, value=value, unit=unit, source_rows=n,
            observed_rows=observed, group=group)
    def add(category, priority, finding, implication, recommendation, evidence):
        findings.append(BusinessInsight(insight_id=f'i{len(findings)+1}', category=category,
            priority=priority, finding=finding, implication=implication,
            recommendation=recommendation, evidence=tuple(evidence), limitations=(caveat,)))
    quality = assess_data_quality(df)
    for col in quality.columns:
        name = col.column
        if col.missing_count:
            add('quality','medium',f'{name}: {col.missing_count} missing observations.',
                'Incomplete observations may affect analysis.', 'Investigate missingness before imputation.',
                [ev('missing_count',(name,),col.missing_count,'count',n,'quality')])
        if col.is_constant is True:
            add('quality','low',f'{name}: one distinct nonmissing value.',
                'The column provides no observed variation.', 'Check whether the column is useful.',
                [ev('distinct_count',(name,),1,'count',col.non_missing_count,'quality')])
    counts = quality.duplicates.counts
    if quality.duplicates.is_available and counts is not None and counts.duplicate_excess_rows:
        add('quality','medium',f'{counts.duplicate_excess_rows} excess exact duplicate rows.',
            'Repeated records may affect totals.', 'Confirm business keys before removing records.',
            [ev('duplicate_excess',tuple(df.columns),counts.duplicate_excess_rows,'count',n,'quality')])
    for name in df.columns:
        dtype = df[name].dtype
        if not (pd.api.types.is_integer_dtype(dtype) or pd.api.types.is_float_dtype(dtype)) or pd.api.types.is_bool_dtype(dtype):
            continue
        if getattr(dtype, "itemsize", 0) > 8:
            continue
        out = detect_iqr_outliers(df,name)
        if out.status == 'available' and out.positions:
            add('anomaly','medium',f'{name}: {len(out.positions)} potential IQR outliers.',
                'Extreme observations may influence summaries.', 'Investigate unusual records; do not delete automatically.',
                [ev('outlier_count',(name,),len(out.positions),'count',out.valid_count,'outlier')])
    if group_column is not None:
        agg = aggregate_groups(df,group_column,measure_column)
        # Require complete, finite, nonnegative observations for share comparisons.
        rows = agg.rows
        measure = df[measure_column]
        if (len(rows)>=2 and agg.excluded_key_count==0 and all(r.valid_count==r.row_count and r.total is not None for r in rows)
                and not bool((measure < 0).any())):
            ordered = sorted(rows,key=lambda r:(-Fraction(r.total),r.key))
            top, bottom = ordered[0], ordered[-1]
            total = sum((Fraction(r.total) for r in rows),Fraction(0))
            cols = (group_column,measure_column)
            # Empty/long labels cannot be represented by the current evidence schema.
            if total>0 and all(r.key.strip() and len(r.key)<=500 for r in rows):
                share = Fraction(top.total)*100/total
                if share >= Fraction(concentration_threshold) and top.total > bottom.total:
                    add('concentration','high',f'{top.key}: {float(share):.2f}% of {measure_column} across observed groups.',
                        'The measured total is concentrated in one group.', 'Investigate group composition and exposure.',
                        [ev('group_share',cols,float(share),'percentage',top.valid_count,'aggregation',top.key),
                         ev('group_total',cols,top.total,'number',top.valid_count,'aggregation',top.key)])
                if bottom.total>0:
                    ratio = Fraction(top.total)/Fraction(bottom.total)
                    if ratio>=Fraction(disparity_threshold) and ratio<=10**308:
                        add('performance','medium',f'{top.key} totals {float(ratio):.2f} times {bottom.key} for {measure_column}.',
                            'Group totals differ; group sizes may explain the difference.', 'Compare group sizes and per-record measures.',
                            [ev('group_ratio',cols,float(ratio),'ratio',n,'aggregation'),
                             ev('highest_total',cols,top.total,'number',top.valid_count,'aggregation',top.key),
                             ev('lowest_total',cols,bottom.total,'number',bottom.valid_count,'aggregation',bottom.key)])
    findings.sort(key=lambda x: {'high':0,'medium':1,'low':2}[x.priority])
    if session.closed or session.revision != snap.revision:
        raise SessionError('Session changed during insight generation')
    return BusinessInsightReport(session_id=snap.session_id,revision=snap.revision,source_rows=n,
        source_columns=tuple(df.columns),insights=tuple(findings[:100]),limitations=(caveat,
        'At most 100 findings; grouping comparisons require explicit columns and complete nonnegative measures.'))
