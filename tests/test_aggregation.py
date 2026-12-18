import pandas as pd
import numpy as np
import pytest
from app.tools.aggregation import aggregate_groups, aggregate_time_series
from app.tools.statistics import StatisticalAnalysisError
from app.schemas.aggregation import AggregationReport


def test_groups():
    df=pd.DataFrame({"g":["B","A","A",None,"C"],"v":[3,1,2,9,np.inf]})
    original=df.copy(deep=True)
    r=aggregate_groups(df,"g","v")
    assert [x.key for x in r.rows]==["A","B","C"]
    assert r.rows[0].total==3 and r.rows[0].mean==1.5
    assert r.rows[2].valid_count==0 and r.rows[2].total is None
    assert r.excluded_key_count==1
    assert AggregationReport.model_validate_json(r.model_dump_json())==r
    pd.testing.assert_frame_equal(df,original)


def test_integer_sum():
    r=aggregate_groups(pd.DataFrame({"g":["A"]*3,"v":[2**62]*3}),"g","v")
    assert r.rows[0].total==3*2**62

@pytest.mark.parametrize("frequency",["day","month","year"])
def test_calendar(frequency):
    dates={"day":["2026-01-02","2026-01-01"],"month":["2026-02-01","2026-01-01"],"year":["2027-01-01","2026-01-01"]}[frequency]
    df=pd.DataFrame({"d":pd.to_datetime(dates),"v":[20,10]})
    r=aggregate_time_series(df,"d","v",frequency=frequency)
    assert r.rows[0].total==10 and r.rows[1].growth_percentage==100
    assert r.rows[0].growth_percentage is None

@pytest.mark.parametrize("values",[[0,10],[-10,10],[None,10]])
def test_undefined_growth(values):
    df=pd.DataFrame({"d":pd.to_datetime(["2026-01-01","2026-02-01"]),"v":values})
    assert aggregate_time_series(df,"d","v").rows[1].growth_percentage is None


def test_gap():
    df=pd.DataFrame({"d":pd.to_datetime(["2026-01-01","2026-03-01",None]),"v":[10,20,30]})
    r=aggregate_time_series(df,"d","v")
    assert r.excluded_key_count==1 and r.rows[1].growth_percentage is None


def test_sample():
    df=pd.read_csv("data/samples/sample_sales.csv")
    assert sum(x.total for x in aggregate_groups(df,"Category","Sales").rows)==258000
    df["Order_Date"]=pd.to_datetime(df["Order_Date"],format="%Y-%m-%d")
    assert aggregate_time_series(df,"Order_Date","Sales").rows[0].total==258000

@pytest.mark.parametrize("keys,values",[([1,2],[1,2]),(["A","B"],[True,False]),(["A","B"],["1","2"])])
def test_invalid(keys,values):
    with pytest.raises(StatisticalAnalysisError):
        aggregate_groups(pd.DataFrame({"g":keys,"v":values}),"g","v")


def test_raw_dates_rejected():
    with pytest.raises(StatisticalAnalysisError):
        aggregate_time_series(pd.DataFrame({"d":["2026-01-01"],"v":[1]}),"d","v")


def test_all_missing_keys():
    r=aggregate_groups(pd.DataFrame({"g":[None,None],"v":[1,2]}),"g","v")
    assert r.rows==() and r.excluded_key_count==2
