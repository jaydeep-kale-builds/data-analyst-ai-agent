from app.schemas.eda import EDAReport
from app.schemas.chart_recommendation import ChartRecommendation, ChartOutcome
from app.services.eda import analyze_dataset
from app.tools import visualization as viz


def recommend_charts(report, *, max_charts=12):
    if type(report) is not EDAReport:
        raise viz.VisualizationError("Expected EDAReport")
    if type(max_charts) is not int or not 1 <= max_charts <= 30:
        raise viz.VisualizationError("Invalid chart limit")

    report = EDAReport.model_validate(report)
    result = []

    def add(kind, source, columns, index, reason):
        result.append(ChartRecommendation(
            kind=kind,
            source=source,
            columns=columns,
            evidence_index=index,
            reason=reason,
        ))

    for i, item in enumerate(report.aggregations):
        if item.rows and any(r.total is not None for r in item.rows):
            kind = "bar" if item.frequency == "category" else "line"
            add(kind, "aggregation",
                (item.group_column, item.measure_column), i,
                "Compare verified aggregation totals")

    available = [
        (i, c) for i, c in enumerate(report.correlations)
        if c.status == "available"
    ]

    if available:
        names = tuple(sorted({
            name for c in report.correlations
            for name in (c.left, c.right)
        }))
        if 2 <= len(names) <= 30:
            add("heatmap", "correlation", names, None,
                "Compare available Pearson relationships")

    for i, item in enumerate(report.categorical):
        if item.frequencies:
            add("bar", "categorical", (item.column,), i,
                "Compare observed category frequencies")

    if report.quality.structure.rows <= 10000:
        for i, item in enumerate(report.numerical):
            if item.count:
                add("histogram", "numerical", (item.column,), i,
                    "Inspect finite numerical observations")

        outliers = {o.column: o for o in report.outliers}

        for i, item in enumerate(report.numerical):
            evidence = outliers.get(item.column)
            if (
                evidence is not None
                and evidence.status == "available"
                and all(v is not None for v in (
                    item.q1, item.median, item.q3
                ))
            ):
                add("box", "numerical", (item.column,), i,
                    "Inspect quartiles and potential outliers")

        for i, item in sorted(
            available,
            key=lambda pair: (-abs(pair[1].coefficient), pair[0]),
        ):
            add("scatter", "correlation",
                (item.left, item.right), i,
                "Explore paired numerical observations")

    return tuple(result[:max_charts])


def generate_recommended_charts(df, *, config=None, max_charts=12):
    # Generate evidence and charts from the same source in one operation.
    # The caller must not mutate the DataFrame concurrently.
    report = analyze_dataset(df, config=config)
    recommendations = recommend_charts(report, max_charts=max_charts)
    outcomes = []

    for rec in recommendations:
        i = rec.evidence_index

        try:
            if rec.source == "categorical":
                artifact = viz.category_bar(report.categorical[i])
            elif rec.source == "aggregation":
                artifact = viz.aggregation_chart(report.aggregations[i])
            elif rec.kind == "histogram":
                artifact = viz.histogram(df, rec.columns[0])
            elif rec.kind == "box":
                artifact = viz.box(df, rec.columns[0])
            elif rec.kind == "scatter":
                artifact = viz.scatter(df, *rec.columns)
            else:
                artifact = viz.correlation_heatmap(report.correlations)

        except viz.VisualizationError as exc:
            outcomes.append(ChartOutcome(
                recommendation=rec,
                status="unavailable",
                reason=str(exc),
            ))
        else:
            outcomes.append(ChartOutcome(
                recommendation=rec,
                status="generated",
                artifact=artifact,
            ))

    return report, tuple(outcomes)
