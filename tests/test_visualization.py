import json
import pandas as pd
import pytest
import plotly.io as pio
from app.tools.visualization import (category_bar, aggregation_chart, histogram, scatter, box, correlation_heatmap, VisualizationError)
from app.tools.statistics import summarize_categorical
from app.tools.aggregation import aggregate_groups, aggregate_time_series
from app.tools.relationships import pearson_correlation
from app.schemas.visualization import ChartArtifact

def trace(a):
    assert ChartArtifact.model_validate_json(a.model_dump_json())==a
    assert len(pio.from_json(a.figure_json).data)==1
    return json.loads(a.figure_json)['data'][0]

def test_category():
    a=category_bar(summarize_categorical(pd.DataFrame({'c':['b','a','a',None]}),'c',top_n=1))
    assert trace(a)['y']==[2] and a.excluded_rows==2

def test_group():
    a=aggregation_chart(aggregate_groups(pd.DataFrame({'c':['a','b','a'],'v':[1,2,3]}),'c','v'))
    assert trace(a)['y']==[4,2]

def test_gap():
    df=pd.DataFrame({'d':pd.to_datetime(['2026-01-01','2026-03-01']),'v':[1,2]})
    t=trace(aggregation_chart(aggregate_time_series(df,'d','v')))
    assert t['y']==[1,None,2] and t['connectgaps'] is False

def test_histogram():
    df=pd.DataFrame({'v':[1.,None,float('inf'),2.]}); original=df.copy(deep=True)
    a=histogram(df,'v'); assert trace(a)['x']==[1.,2.] and a.excluded_rows==2
    pd.testing.assert_frame_equal(df,original)

def test_scatter():
    df=pd.DataFrame({'a':[1.,None,3.],'b':[2.,4.,None]},index=[0,0,0])
    a=scatter(df,'a','b'); assert trace(a)['x']==[1.] and trace(a)['y']==[2.]

def test_box():
    a=box(pd.DataFrame({'v':[1,2,3,4,100]}),'v'); t=trace(a)
    assert t['q1']==[2] and t['median']==[3] and t['q3']==[4] and t['upperfence']==[4]

def test_heatmap():
    df=pd.DataFrame({'a':[1,2,3],'b':[2,4,6],'c':[1,1,1]})
    a=correlation_heatmap((pearson_correlation(df,'a','b'),pearson_correlation(df,'a','c')))
    z=trace(a)['z']; assert z[0][1]==pytest.approx(1) and z[0][2] is None and z[0][0] is None

@pytest.mark.parametrize('values',[[None,None],[float('inf'),float('-inf')],[True,False],['1','2'],[2**53,2**53+1]])
def test_invalid(values):
    with pytest.raises(VisualizationError): histogram(pd.DataFrame({'v':values}),'v')

def test_limit():
    with pytest.raises(VisualizationError): histogram(pd.DataFrame({'v':[1,2]}),'v',max_points=1)

def test_duplicate_pairs():
    r=pearson_correlation(pd.DataFrame({'a':[1,2,3],'b':[1,2,3]}),'a','b')
    with pytest.raises(VisualizationError): correlation_heatmap((r,r))

def test_sample():
    df=pd.read_csv('data/samples/sample_sales.csv'); original=df.copy(deep=True)
    for a in (histogram(df,'Sales'),scatter(df,'Sales','Profit'),box(df,'Sales'),category_bar(summarize_categorical(df,'Region')),aggregation_chart(aggregate_groups(df,'Category','Sales'))): trace(a)
    pd.testing.assert_frame_equal(df,original)
