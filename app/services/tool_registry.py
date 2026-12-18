import json
from typing import Annotated, Literal

import pandas as pd
from pydantic import Field, ValidationError
from app.schemas.llm import LLMSchema, ToolCall, ToolDefinition, LLMMessage
from app.services.data_quality_service import assess_data_quality
from app.tools.statistics import summarize_numerical, summarize_categorical
from app.tools.relationships import detect_iqr_outliers, pearson_correlation
from app.tools.aggregation import aggregate_groups, aggregate_time_series
from app.services.eda import analyze_dataset
from app.services.chart_recommendation import generate_recommended_charts

Column = Annotated[str, Field(min_length=1, max_length=500)]

class Empty(LLMSchema):
    pass

class Single(LLMSchema):
    column: Column

class Category(Single):
    top_n: int = Field(default=10, ge=1, le=100)

class Outlier(Single):
    multiplier: float = Field(default=1.5, gt=0, le=100)

class Pair(LLMSchema):
    left: Column
    right: Column

class Group(LLMSchema):
    group_column: Column
    measure_column: Column

class Temporal(LLMSchema):
    date_column: Column
    measure_column: Column
    frequency: Literal["day", "month", "year"] = "month"

class Charts(LLMSchema):
    max_charts: int = Field(default=6, ge=1, le=12)

class ToolResult(LLMSchema):
    call_id: str
    name: str
    status: Literal["ok", "unknown_tool", "invalid_arguments", "analysis_error", "result_too_large"]
    content_json: str

    def as_message(self):
        return LLMMessage(role="tool", tool_call_id=self.call_id, content=self.content_json)


def _overview(df):
    return {"rows": len(df), "columns": [{"name": name, "dtype": str(dtype)} for name, dtype in zip(df.columns, df.dtypes)]}


def _charts(df, **kwargs):
    report, outcomes = generate_recommended_charts(df, **kwargs)
    return {"outcomes": [o.model_dump(mode="json", exclude={"artifact": {"figure_json"}}) for o in outcomes]}


class ToolRegistry:
    """Read-only tools for a trusted, scalar-valued in-memory dataset."""
    def __init__(self, df, *, max_result_bytes=24000):
        if type(df) is not pd.DataFrame:
            raise TypeError("Expected DataFrame")
        if type(max_result_bytes) is not int or not 256 <= max_result_bytes <= 80000:
            raise ValueError("Invalid result limit")
        if len(df) > 100000 or len(df.columns) > 100:
            raise ValueError("Dataset exceeds registry limits")
        if df.columns.nlevels != 1 or not df.columns.is_unique or any(type(c) is not str or not c.strip() or len(c)>500 for c in df.columns):
            raise ValueError("Unsupported column structure")
        self._df = df.copy(deep=True)
        self._limit = max_result_bytes
        self._tools = {
            "dataset_overview": (Empty, _overview, "Return dataset dimensions and column types."),
            "assess_data_quality": (Empty, assess_data_quality, "Assess missing values, duplicates and quality."),
            "summarize_numerical": (Single, summarize_numerical, "Calculate numerical descriptive statistics."),
            "summarize_categorical": (Category, summarize_categorical, "Return top category frequencies."),
            "detect_iqr_outliers": (Outlier, detect_iqr_outliers, "Detect potential outliers using IQR."),
            "pearson_correlation": (Pair, pearson_correlation, "Calculate pairwise Pearson correlation."),
            "aggregate_groups": (Group, aggregate_groups, "Calculate totals and means by text category."),
            "aggregate_time_series": (Temporal, aggregate_time_series, "Aggregate native datetime columns by calendar period."),
            "analyze_dataset": (Empty, analyze_dataset, "Perform default exploratory analysis."),
            "generate_recommended_charts": (Charts, _charts, "Generate charts and return metadata without raw figure data."),
        }

    def definitions(self):
        return tuple(ToolDefinition(name=name, description=desc, parameters_json=json.dumps(schema.model_json_schema())) for name,(schema,_,desc) in self._tools.items())

    def execute(self, call):
        if type(call) is not ToolCall:
            raise TypeError("Expected ToolCall")
        call = ToolCall.model_validate(call)
        def result(status, data=None):
            payload = json.dumps({"status": status, "data": data}, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
            if len(payload.encode("utf-8")) > self._limit:
                status = "result_too_large"
                payload = '{"status":"result_too_large","data":null}'
            return ToolResult(call_id=call.id, name=call.name, status=status, content_json=payload)
        if call.name not in self._tools:
            return result("unknown_tool")
        schema, function, _ = self._tools[call.name]
        try:
            args = schema.model_validate(call.parse_arguments()).model_dump()
            for key in ("column", "left", "right", "group_column", "measure_column", "date_column"):
                if key in args and args[key] not in self._df.columns:
                    return result("invalid_arguments")
        except (ValueError, ValidationError):
            return result("invalid_arguments")
        try:
            value = function(self._df, **args)
        except ValueError:
            return result("analysis_error")
        if isinstance(value, LLMSchema) or hasattr(value, "model_dump"):
            value = value.model_dump(mode="json")
        return result("ok", value)
