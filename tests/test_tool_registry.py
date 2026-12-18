import json
import pandas as pd
import pytest
from app.schemas.llm import ToolCall
from app.services.tool_registry import ToolRegistry

@pytest.fixture
def df():
    return pd.DataFrame({"Region": ["West", "East", "West", "East"], "Sales": [10, 20, 30, 40], "Profit": [1, 2, 3, 4]})

def call(name, args="{}"):
    return ToolCall(id="call_1", name=name, arguments_json=args)

def test_definitions(df):
    definitions = ToolRegistry(df).definitions()
    assert len(definitions) == 10
    assert all(json.loads(t.parameters_json)["additionalProperties"] is False for t in definitions)

@pytest.mark.parametrize("name,args", [
    ("dataset_overview", "{}"),
    ("assess_data_quality", "{}"),
    ("summarize_numerical", '{"column":"Sales"}'),
    ("summarize_categorical", '{"column":"Region"}'),
    ("detect_iqr_outliers", '{"column":"Sales"}'),
    ("pearson_correlation", '{"left":"Sales","right":"Profit"}'),
    ("aggregate_groups", '{"group_column":"Region","measure_column":"Sales"}'),
    ("analyze_dataset", "{}"),
    ("generate_recommended_charts", "{}"),
])
def test_read_only(df,name,args):
    original = df.copy(deep=True)
    result = ToolRegistry(df).execute(call(name,args))
    assert result.status == "ok"
    assert result.as_message().tool_call_id == "call_1"
    pd.testing.assert_frame_equal(df,original)

def test_temporal(df):
    df["Date"] = pd.date_range("2026-01-01", periods=4)
    assert ToolRegistry(df).execute(call("aggregate_time_series", '{"date_column":"Date","measure_column":"Sales"}')).status == "ok"

@pytest.mark.parametrize("args", ['{}','{"column":"missing"}','{"column":1}','{"column":"Sales","extra":true}','{"column":"Sales","column":"Profit"}','[]'])
def test_invalid(df,args):
    assert ToolRegistry(df).execute(call("summarize_numerical",args)).status == "invalid_arguments"

def test_unknown(df):
    assert ToolRegistry(df).execute(call("execute_python")).status == "unknown_tool"

def test_limit(df):
    assert ToolRegistry(df,max_result_bytes=256).execute(call("assess_data_quality")).status == "result_too_large"

def test_analysis_error(df):
    assert ToolRegistry(df).execute(call("summarize_numerical",'{"column":"Region"}')).status == "analysis_error"

def test_unexpected(df,monkeypatch):
    def fail(*args,**kwargs):
        raise RuntimeError("unexpected")
    monkeypatch.setattr("app.services.tool_registry.summarize_numerical",fail)
    with pytest.raises(RuntimeError):
        ToolRegistry(df).execute(call("summarize_numerical",'{"column":"Sales"}'))

def test_group_totals(df):
    result=ToolRegistry(df).execute(call("aggregate_groups",'{"group_column":"Region","measure_column":"Sales"}'))
    assert {r["key"]:r["total"] for r in json.loads(result.content_json)["data"]["rows"]} == {"East":60,"West":40}
