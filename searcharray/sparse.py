import numpy as np
from searcharray.roaringish.roaringish_ops import as_dense
import numbers


class SparseArray:
    """A sparse array, doc_ids and scores / values associated with them."""

    def __init__(self,
                 doc_ids: np.ndarray,
                 values: np.ndarray,
                 size: int):
        if isinstance(doc_ids, list):
            doc_ids = np.array(doc_ids, dtype=np.uint32)
        if isinstance(values, list):
            values = np.array(values, dtype=np.float32)
        self.doc_ids = doc_ids
        self.values = values
        self.size = size
        if len(doc_ids) != len(values):
            raise ValueError("doc_ids and values must have the same length")
        if doc_ids.ndim != 1 or values.ndim != 1:
            raise ValueError("doc_ids and values must be 1-dimensional")
        if size < len(doc_ids):
            raise ValueError("size must be greater than or equal to the number of non-zero entries")

    def __eq__(self, other):
        if not isinstance(other, SparseArray):
            return False
        return (
            np.array_equal(self.doc_ids, other.doc_ids) and
            np.array_equal(self.values, other.values) and
            self.size == other.size
        )

    def __len__(self):
        return self.size

    def to_numpy(self):
        return as_dense(self.doc_ids, self.termfreqs, len(self))

    def __add__(self, other):
        if isinstance(other, SparseArray):
            shared_doc_ids = np.intersect1d(self.doc_ids, other.doc_ids)

            self_values = self.values.copy()
            self_doc_ids = self.doc_ids.copy()

            add_to_self_indices_sink = np.argwhere(np.isin(shared_doc_ids, self.doc_ids)).flatten()
            other_source_indices = np.argwhere(np.isin(shared_doc_ids, other.doc_ids)).flatten()
            other_different_mask = np.isin(other.doc_ids, shared_doc_ids, invert=True)
            assert len(add_to_self_indices_sink) == len(other_source_indices)
            self_values[add_to_self_indices_sink] += other.values[other_source_indices]
            # Now concat new doc ids and values from other that are not in self
            new_doc_ids = np.concatenate([self_doc_ids, other.doc_ids[other_different_mask]])
            new_values = np.concatenate([self_values, other.values[other_different_mask]])
            return SparseArray(new_doc_ids, new_values, self.size)

        elif isinstance(other, numbers.Number):
            # Add a scalar to the sparse array
            new_values = self.values + other
            return SparseArray(self.doc_ids, new_values, self.size)
        else:
            raise TypeError(f"Unsupported type for addition: {type(other)}")
