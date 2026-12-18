import pandas as pd
import pytest
from app.services.dataset_session import DatasetSession
from app.services.business_insight import generate_business_insights


def run(values, **kwargs):
    s=DatasetSession(pd.DataFrame({'Region':['West','West','East','East'],'Sales':values}))
    return generate_business_insights(s,group_column='Region',measure_column='Sales',**kwargs)


def test_concentration():
    r=run([40,40,10,10]); i=next(i for i in r.insights if i.category=='concentration')
    assert i.evidence[0].value==80
    assert i.evidence[1].value==80


def test_disparity():
    i=next(i for i in run([40,40,10,10]).insights if i.category=='performance')
    assert i.evidence[0].value==4


@pytest.mark.parametrize('values', [[-1,80,10,10],[0,0,0,0],[None,80,10,10]])
def test_no_invalid_share(values):
    assert not any(i.category in ('concentration','performance') for i in run(values).insights)


def test_threshold():
    assert not any(i.category=='concentration' for i in run([40,40,10,10],concentration_threshold=90).insights)


def test_quality():
    s=DatasetSession(pd.DataFrame({'A':[1,1,None]}))
    r=generate_business_insights(s)
    assert any(e.metric=='missing_count' and e.value==1 for i in r.insights for e in i.evidence)


def test_outlier():
    s=DatasetSession(pd.DataFrame({'A':[1,2,3,4,100]}))
    assert any(i.category=='anomaly' for i in generate_business_insights(s).insights)


def test_preservation():
    df=pd.DataFrame({'A':[1,2,3]}); s=DatasetSession(df)
    r=generate_business_insights(s)
    assert r.session_id==s.session_id and r.revision==0
    pd.testing.assert_frame_equal(df,s.snapshot().dataframe)


def test_partial_group():
    with pytest.raises(ValueError): generate_business_insights(DatasetSession(pd.DataFrame({'A':[1]})),group_column='A')
