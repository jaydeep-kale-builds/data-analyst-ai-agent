import pandas as pd
import pytest
from app.services.data_quality_service import collect_distinct_count, collect_column_evidence

@pytest.mark.parametrize("storage", ["python", "pyarrow"])
@pytest.mark.parametrize("values,expected", [
    (["A", None, "A", "B"], 2),
    (["", " ", "", None], 2),
    ([None, None], 0),
    (["é", "e", "é"], 2),
    (["A", "a", "A"], 2),
])
def test_string_storage(storage, values, expected):
    source = pd.Series(values, dtype=pd.StringDtype(storage=storage), name="original")
    source.attrs["preservation"] = "required"
    before = source.copy(deep=True)
    assert source.dtype.storage == storage
    result = collect_distinct_count(source)
    assert type(result) is int and result == expected
    assert collect_column_evidence(source, column="text").distinct_non_missing_count == expected
    pd.testing.assert_series_equal(source, before)
    assert source.attrs == before.attrs

def test_generic_arrow_storage_remains_unsupported():
    import pyarrow as pa
    source = pd.Series([1, 2, 1], dtype=pd.ArrowDtype(pa.int64()))
    assert collect_distinct_count(source) is None
