from dataclasses import dataclass
from uuid import uuid4
import pandas as pd
from app.tools.ingestion import load_dataset
from app.services.data_quality_service import assess_data_quality
from app.services.cleaning_workflow import prepare_cleaning_proposal, execute_approved_cleaning, fingerprint_proposal
from app.schemas.cleaning_workflow import CleaningApproval
from app.services.tool_registry import ToolRegistry

class SessionError(RuntimeError):
    pass

@dataclass(frozen=True, slots=True)
class SessionProposal:
    session_id: str
    revision: int
    proposal_id: str
    proposal: object

@dataclass(frozen=True, slots=True)
class SessionSnapshot:
    session_id: str
    revision: int
    dataframe: pd.DataFrame

class DatasetSession:
    """Single-user session for trusted scalar-valued local datasets."""
    def __init__(self, df):
        if type(df) is not pd.DataFrame:
            raise TypeError('Expected DataFrame')
        if df.empty:
            raise SessionError('Empty dataset')
        ToolRegistry(df)  # enforce existing analytical structure limits
        self._df = df.copy(deep=True)
        self._id = uuid4().hex
        self._revision = 0
        self._pending = None

    @classmethod
    def from_file(cls, path, *, encoding='utf-8-sig', sheet_name=0):
        return cls(load_dataset(path, encoding=encoding, sheet_name=sheet_name))

    @property
    def session_id(self):
        return self._id

    @property
    def revision(self):
        return self._revision

    @property
    def closed(self):
        return self._df is None

    def _require_open(self):
        if self.closed:
            raise SessionError('Session closed')

    def snapshot(self):
        self._require_open()
        return SessionSnapshot(self._id, self._revision, self._df.copy(deep=True))

    def quality(self):
        return assess_data_quality(self.snapshot().dataframe)

    def prepare_cleaning(self, *, policy=None):
        self._require_open()
        proposal = prepare_cleaning_proposal(self.snapshot().dataframe, policy=policy)
        ticket = SessionProposal(self._id, self._revision, uuid4().hex, proposal)
        self._pending = ticket
        return ticket

    def apply_cleaning(self, ticket, *, approval):
        self._require_open()
        if type(ticket) is not SessionProposal or ticket is not self._pending:
            raise SessionError('Stale or foreign proposal')
        if type(approval) is not CleaningApproval:
            raise SessionError('Explicit approval required')
        if approval.proposal_fingerprint != fingerprint_proposal(ticket.proposal):
            raise SessionError('Approval mismatch')
        result = execute_approved_cleaning(self.snapshot().dataframe, ticket.proposal, approval=approval)
        candidate = result.dataframe.copy(deep=True)
        if candidate.empty:
            raise SessionError('Cleaning produced empty dataset')
        ToolRegistry(candidate)
        self._df = candidate
        self._revision += 1
        self._pending = None
        return result

    def close(self):
        self._pending = None
        self._df = None
