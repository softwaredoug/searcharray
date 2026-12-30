from searcharray.sparse import SparseArray
from test_utils import w_scenarios
import numpy as np


scenarios = {
    "two_arrays": {
        "arr1": SparseArray(doc_ids=[0, 1, 2, 3], values=[1.0, 2.0, 3.0, 4.0], size=100),
        "arr2": SparseArray(doc_ids=[0, 1, 2, 3], values=[1.0, 2.0, 3.0, 4.0], size=100),
        "expected": SparseArray(doc_ids=[0, 1, 2, 3], values=[2.0, 4.0, 6.0, 8.0], size=100),
    },
    "disjoint_arrays": {
        "arr1": SparseArray(doc_ids=[0, 1, 2, 3], values=[1.0, 2.0, 3.0, 4.0], size=100),
        "arr2": SparseArray(doc_ids=[0, 1, 2, 4], values=[1.0, 2.0, 3.0, 5.0], size=100),
        "expected": SparseArray(doc_ids=[0, 1, 2, 3, 4], values=[2.0, 4.0, 6.0, 4.0, 5.0], size=100),
    }
}


@w_scenarios(scenarios)
def test_sparse_add(arr1, arr2, expected):
    result = arr1 + arr2
    assert result == expected
    assert np.all(result.doc_ids == expected.doc_ids)
    assert np.all(result.values == expected.values)
    assert len(result) == len(expected)
