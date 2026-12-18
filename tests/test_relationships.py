import pandas as pd
import numpy as np
import pytest
from app.tools.relationships import detect_iqr_outliers, pearson_correlation
from app.tools.statistics import StatisticalAnalysisError

def test_sales():
    df=pd.read_csv("data/samples/sample_sales.csv")
    original=df.copy(deep=True)
    r=detect_iqr_outliers(df,"Sales")
    assert (r.lower_fence,r.upper_fence,r.positions)==(-36375,74625,(0,))
    c=pearson_correlation(df,"Sales","Profit")
    assert c.coefficient==pytest.approx(df.Sales.corr(df.Profit))
    pd.testing.assert_frame_equal(df,original)
    assert type(r).model_validate_json(r.model_dump_json())==r
    assert type(c).model_validate_json(c.model_dump_json())==c

@pytest.mark.parametrize("values,expected", [([1,1,1,1,100],(4,)),([1,1,1,1],()),([-100,1,1,1,1],(0,)),([1,1,1,1,np.nan,np.inf],())])
def test_outliers(values,expected):
    df=pd.DataFrame({"x":values},index=[0]*len(values))
    assert detect_iqr_outliers(df,"x").positions==expected

@pytest.mark.parametrize("values", [[1],[1,2,3],[np.nan,np.inf]])
def test_small(values):
    assert detect_iqr_outliers(pd.DataFrame({"x":values}),"x").status=="insufficient_observations"

@pytest.mark.parametrize("m", [0,-1,True,float("nan"),float("inf"),101,"1.5"])
def test_multiplier(m):
    with pytest.raises(StatisticalAnalysisError): detect_iqr_outliers(pd.DataFrame({"x":[1,2,3,4]}),"x",multiplier=m)

@pytest.mark.parametrize("y,r", [([1,2,3,4],1),([4,3,2,1],-1),([1,0,0,1],0)])
def test_correlation(y,r):
    assert pearson_correlation(pd.DataFrame({"x":[1,2,3,4],"y":y}),"x","y").coefficient==pytest.approx(r,abs=1e-14)

def test_pairwise():
    df=pd.DataFrame({"x":[1,2,np.nan,4,5],"y":[2,4,6,np.inf,10]},index=[1]*5)
    r=pearson_correlation(df,"x","y")
    assert r.paired_count==3 and r.excluded_count==2 and r.coefficient==pytest.approx(1)

def test_constant():
    assert pearson_correlation(pd.DataFrame({"x":[1,1,1],"y":[1,2,3]}),"x","y").status=="constant_column"

def test_insufficient():
    assert pearson_correlation(pd.DataFrame({"x":[1,2],"y":[1,2]}),"x","y").status=="insufficient_observations"

def test_large_integers():
    df=pd.DataFrame({"x":[2**62+i for i in range(4)],"y":[1,2,3,4]})
    assert pearson_correlation(df,"x","y").coefficient==pytest.approx(1)

def test_extreme_floats():
    df=pd.DataFrame({"x":[-1e308,-1e308,1e308,1e308],"y":[-1,-1,1,1]})
    assert detect_iqr_outliers(df,"x").status=="unrepresentable_fences"
    assert pearson_correlation(df,"x","y").coefficient==pytest.approx(1)

@pytest.mark.parametrize("values", [[True,False],["1","2"],[1j,2j]])
def test_invalid_dtype(values):
    with pytest.raises(StatisticalAnalysisError): detect_iqr_outliers(pd.DataFrame({"x":values}),"x")

def test_same_column():
    with pytest.raises(StatisticalAnalysisError): pearson_correlation(pd.DataFrame({"x":[1,2,3]}),"x","x")
