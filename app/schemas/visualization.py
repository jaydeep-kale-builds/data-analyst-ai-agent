"""Immutable chart transport contract."""
import json
from typing import Literal, Annotated
from pydantic import Field, model_validator
from app.schemas.statistics import StatisticsSchema, Count, PositiveCount

class ChartArtifact(StatisticsSchema):
    schema_version: Literal['1.0']='1.0'
    kind: Literal['bar','line','histogram','scatter','box','heatmap']
    columns: tuple[str,...]
    source_rows: PositiveCount
    plotted_items: PositiveCount
    excluded_rows: Count | None
    notes: tuple[str,...]=()
    figure_json: Annotated[str,Field(max_length=4000000)]

    @model_validator(mode='after')
    def check(self):
        if not self.columns or any(not c.strip() for c in self.columns) or len(set(self.columns))!=len(self.columns):
            raise ValueError('Invalid columns')
        if self.excluded_rows is not None and self.excluded_rows>self.source_rows:
            raise ValueError('Invalid excluded rows')
        def reject(value): raise ValueError('Nonfinite JSON constant')
        data=json.loads(self.figure_json,parse_constant=reject)
        expected={'line':'scatter','scatter':'scatter'}.get(self.kind,self.kind)
        if not isinstance(data,dict) or not isinstance(data.get('data'),list) or len(data['data'])!=1 or not isinstance(data['data'][0],dict) or data['data'][0].get('type')!=expected:
            raise ValueError('Unexpected figure trace')
        return self
