import pandas as pd
import pytest
from app.services.dataset_session import DatasetSession, SessionError
from app.schemas.cleaning_policy import CleaningPolicy
from app.schemas.cleaning_workflow import CleaningApproval
from app.services.cleaning_workflow import fingerprint_proposal

@pytest.fixture
def df():
    return pd.DataFrame({'Region':[' West ', 'East'], 'Sales':[10,20]})

def prepare(s):
    return s.prepare_cleaning(policy=CleaningPolicy(strip_whitespace=True))

def approve(t):
    return CleaningApproval(proposal_fingerprint=fingerprint_proposal(t.proposal))

def test_identity(df):
    a,b=DatasetSession(df),DatasetSession(df)
    assert a.session_id != b.session_id and a.revision == 0

def test_isolation(df):
    s=DatasetSession(df)
    df.iloc[0,1]=99
    snap=s.snapshot()
    snap.dataframe.iloc[0,1]=88
    assert s.snapshot().dataframe.iloc[0,1]==10

def test_quality(df):
    assert DatasetSession(df).quality().structure.rows==2

def test_cleaning(df):
    s=DatasetSession(df); t=prepare(s)
    r=s.apply_cleaning(t,approval=approve(t))
    assert s.revision==1
    assert s.snapshot().dataframe.iloc[0,0]=='West'
    r.dataframe.iloc[0,1]=99
    assert s.snapshot().dataframe.iloc[0,1]==10
    assert df.iloc[0,0]==' West '
    with pytest.raises(SessionError): s.apply_cleaning(t,approval=approve(t))

def test_foreign(df):
    a,b=DatasetSession(df),DatasetSession(df); t=prepare(a)
    with pytest.raises(SessionError): b.apply_cleaning(t,approval=approve(t))

def test_replaced(df):
    s=DatasetSession(df); t=prepare(s); prepare(s)
    with pytest.raises(SessionError): s.apply_cleaning(t,approval=approve(t))

def test_approval(df):
    s=DatasetSession(df); t=prepare(s)
    with pytest.raises(SessionError): s.apply_cleaning(t,approval=None)
    assert s.revision==0

def test_failure(df,monkeypatch):
    s=DatasetSession(df); t=prepare(s)
    def fail(*a,**k): raise RuntimeError('failure')
    monkeypatch.setattr('app.services.dataset_session.execute_approved_cleaning',fail)
    with pytest.raises(RuntimeError): s.apply_cleaning(t,approval=approve(t))
    assert s.revision==0
    pd.testing.assert_frame_equal(s.snapshot().dataframe,df)

def test_close(df):
    s=DatasetSession(df); s.close(); s.close()
    assert s.closed
    with pytest.raises(SessionError): s.snapshot()
    with pytest.raises(SessionError): s.prepare_cleaning()

def test_empty():
    with pytest.raises(SessionError): DatasetSession(pd.DataFrame())

def test_file(tmp_path):
    p=tmp_path/'sales.csv'; p.write_text('Region,Sales\nWest,10\n',encoding='utf-8')
    assert DatasetSession.from_file(p).snapshot().dataframe.iloc[0,1]==10
