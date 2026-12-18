import pandas as pd
import pytest
from app.services.dataset_session import DatasetSession, SessionError
from app.services.business_insight import generate_business_insights
from app.services.insight_validation import validate_business_insights

OPTIONS = dict(group_column="Region", measure_column="Sales")

@pytest.fixture
def case():
    s = DatasetSession(pd.DataFrame({"Region": ["West", "West", "East", "East"], "Sales": [40,40,10,10]}))
    return s, generate_business_insights(s, **OPTIONS)


def test_valid(case):
    s,r = case
    assert validate_business_insights(s,r,**OPTIONS) == r

@pytest.mark.parametrize("change", [{"value":75.0},{"group":"East"},{"observed_rows":1},{"metric":"unknown"}])
def test_evidence(case,change):
    s,r = case
    i=r.insights[0]
    e=i.evidence[0].model_copy(update=change)
    altered=i.model_copy(update={"evidence":(e,*i.evidence[1:])})
    with pytest.raises(ValueError):
        validate_business_insights(s,r.model_copy(update={"insights":(altered,*r.insights[1:])}),**OPTIONS)

@pytest.mark.parametrize("change", [{"finding":"Fabricated claim"},{"recommendation":"Unverified action"},{"priority":"low"}])
def test_text(case,change):
    s,r=case
    altered=r.insights[0].model_copy(update=change)
    with pytest.raises(ValueError):
        validate_business_insights(s,r.model_copy(update={"insights":(altered,*r.insights[1:])}),**OPTIONS)


def test_foreign(case):
    s,r=case
    other=DatasetSession(s.snapshot().dataframe)
    with pytest.raises(SessionError): validate_business_insights(other,r,**OPTIONS)


def test_closed(case):
    s,r=case
    s.close()
    with pytest.raises(SessionError): validate_business_insights(s,r,**OPTIONS)


def test_omission(case):
    s,r=case
    with pytest.raises(ValueError): validate_business_insights(s,r.model_copy(update={"insights":()}),**OPTIONS)


def test_configuration(case):
    s,r=case
    with pytest.raises(ValueError): validate_business_insights(s,r,**OPTIONS,concentration_threshold=90)


def test_revision(case):
    s,r=case
    with pytest.raises(SessionError): validate_business_insights(s,r.model_copy(update={"revision":1}),**OPTIONS)
