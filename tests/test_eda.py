import pandas as pd
import pytest
from app.schemas.eda import EDAConfig, EDAReport, AggregationRequest
from app.services.eda import analyze_dataset
from app.tools.statistics import StatisticalAnalysisError


def test_sample():
    df=pd.read_csv("data/samples/sample_sales.csv")
    df["Order_Date"]=pd.to_datetime(df["Order_Date"],format="%Y-%m-%d")
    original=df.copy(deep=True)
    config=EDAConfig(aggregations=(AggregationRequest(key="Category",measure="Sales"),AggregationRequest(key="Order_Date",measure="Sales",frequency="month")))
    r=analyze_dataset(df,config=config)
    assert "Order_ID" not in [x.column for x in r.numerical]
    assert next(x for x in r.numerical if x.column=="Sales").sum==258000
    assert sum(x.total for x in r.aggregations[0].rows)==258000
    assert r.aggregations[1].rows[0].total==258000
    assert EDAReport.model_validate_json(r.model_dump_json())==r
    pd.testing.assert_frame_equal(df,original)


def test_explicit():
    df=pd.DataFrame({"id":[1,2,3],"v":[2,4,6]})
    r=analyze_dataset(df,config=EDAConfig(numerical_columns=("id",),categorical_columns=(),include_outliers=False,include_correlations=False))
    assert [x.column for x in r.numerical]==["id"]
    assert not r.outliers and not r.correlations and not r.categorical


def test_limits():
    r=analyze_dataset(pd.DataFrame({"a":[1],"b":[2],"c":[3]}),config=EDAConfig(max_columns=1))
    assert len(r.numerical)==1 and not r.correlations
    assert sum(n.reason=="column_limit" for n in r.notices)==2

@pytest.mark.parametrize("df",[pd.DataFrame(),pd.DataFrame([[1,2]],columns=["a","a"])])
def test_structure(df):
    r=analyze_dataset(df)
    assert not r.quality.has_full_assessment and not r.numerical


def test_unknown():
    with pytest.raises(StatisticalAnalysisError):
        analyze_dataset(pd.DataFrame({"a":[1]}),config=EDAConfig(numerical_columns=("missing",)))


def test_pairs():
    r=analyze_dataset(pd.DataFrame({"a":[1,2,3],"b":[2,4,6],"c":[3,2,1]}))
    assert len(r.correlations)==3 and len(r.outliers)==3


def test_mixed():
    r=analyze_dataset(pd.DataFrame({"a":pd.Series(["x",1],dtype=object)}))
    assert not r.categorical and r.notices[0].reason=="mixed_categories"


def test_dependency_failure(monkeypatch):
    def fail(*args,**kwargs):
        raise RuntimeError("unexpected")
    monkeypatch.setattr("app.services.eda.summarize_numerical",fail)
    with pytest.raises(RuntimeError,match="unexpected"):
        analyze_dataset(pd.DataFrame({"a":[1]}))
