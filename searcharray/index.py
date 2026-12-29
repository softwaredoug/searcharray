"""Pandas-agnostic search index for full-text search."""
from typing import Iterable, Optional, Union, List
from searcharray.indexing import build_index_from_tokenizer, build_index_from_terms_list

# TODO: replace
from pandas.api.types import is_list_like
from searcharray.term_dict import TermMissingError
import pandas as pd
import numpy as np
import json
import logging
from searcharray.roaringish.roaringish_ops import as_dense
from searcharray.similarity import Similarity, default_bm25


logger = logging.getLogger(__name__)


def ws_tokenizer(string):
    if pd.isna(string):
        return []
    if not isinstance(string, str):
        raise ValueError("Expected a string")
    return string.split()


class Terms:
    """An indexed search doc - a single bag of tokenized words and positions."""

    def __init__(self,
                 postings,
                 doc_len: int = 0,
                 posns: Optional[dict] = None,
                 encoded=False):
        self.postings = postings
        self.posns = None
        self.encoded = encoded
        self.doc_len = doc_len
        self.posns = posns

    def _validate_posns(self):
        # (For testing/assertions) - Confirm every term in positions also in postings
        if self.posns is None:
            return
        for term in self.posns:
            if term not in self.postings:
                raise ValueError(f"Term {term} in positions but not in postings. ")

    def termfreq(self, token):
        return self.postings[token]

    def terms(self):
        return self.postings.items()

    def positions(self, term=None):
        if self.posns is None:
            return {}
        if term is None:
            posns = self.posns.items()
        else:
            posns = self.posns[term]
        return posns

    def raw_positions(self, term_dict, term=None):
        if self.posns is None:
            return {}
        if term is None:
            posns = [(term_dict.get_term_id(term), posns) for term, posns in self.posns.items()]
        else:
            posns = [(term_dict.get_term_id(term), self.posns[term])]
        return posns

    def tf_to_dense(self, term_dict):
        """Convert to a dense vector of term frequencies."""
        dense = np.zeros(len(term_dict))
        for term, freq in self.terms():
            dense[term_dict.get_term_id(term)] = freq
        return dense

    def __len__(self):
        return len(self.postings)

    def __repr__(self):
        posting_keys = set(self.postings.keys())
        rval = f"Terms({posting_keys})"
        return rval

    def __str__(self):
        return repr(self)

    def __eq__(self, other):
        # Flip to the other implementation if we're comparing to a SearchArray
        # to get a boolean array back
        if not isinstance(other, Terms):
            return other == self
        same_postings = isinstance(other, Terms) and self.postings == other.postings
        if same_postings and self.doc_len == other.doc_len:
            return True
        return False

    def __lt__(self, other):
        # return isinstance(other, Terms) and hash(self) < hash(other)
        keys_both = set(self.postings.keys()).union(set(other.postings.keys()))
        # Sort lexically
        keys_both = sorted(keys_both)

        # Iterate as if these are two vectors of the same large dimensional vector sparse
        for key in keys_both:
            lhs_val = 0
            rhs_val = 0
            try:
                lhs_val = self.postings[key]
            except KeyError:
                pass

            try:
                rhs_val = other.postings[key]
            except KeyError:
                pass

            if lhs_val < rhs_val:
                return True
            elif lhs_val > rhs_val:
                return False
            else:
                continue
        return False

    def __le__(self, other):
        return self < other or self == other

    def __gt__(self, other):
        return not (self < other) and self != other

    def __hash__(self):
        return hash(json.dumps(self.postings, sort_keys=True))


class SearchIndex:
    """Pandas agnostic embeddable full-text search index built on roaringish algorithm."""

    def __init__(self, postings, tokenizer=ws_tokenizer, avoid_copies=True):
        # Check dtype, raise TypeError
        if not is_list_like(postings):
            raise TypeError("Expected list-like object, got {}".format(type(postings)))

        self.avoid_copies = avoid_copies
        self.tokenizer = tokenizer
        self.term_mat, self.posns, \
            self.term_dict, self.avg_doc_length, \
            self.doc_lens = build_index_from_terms_list(postings, Terms)
        self.corpus_size = len(self.doc_lens)

    @classmethod
    def index(cls, array: Iterable,
              tokenizer=ws_tokenizer,
              truncate=False,
              batch_size=100000,
              avoid_copies=True,
              workers=4,
              cache_gt_than=25,
              data_dir: Optional[str] = None,
              autowarm=True) -> 'SearchIndex':
        """Index an array of strings into SearchArray using tokenizer.

        Parameters
        ----------
        array : Iterable
            A list of strings to index
        tokenizer : Callable
            A function that takes a string and returns an iterable of tokens
        truncate : bool
            If true, truncate the tokenized strings to a maximum length (2^18-1)
        batch_size : int
            For tuning memory usage, the number of strings to encode at once.
            (which will be merged into one index at the end). Higher the more memory
            will be used.
        avoid_copies : bool
            If true, avoid copying the term dictionary and positions during normal
            pandas copy operations
        autowarm : bool
            If true, precompute docfreq / term freqs for most common terms
            after indexing
        """
        if not is_list_like(array):
            raise TypeError("Expected list-like object, got {}".format(type(array)))

        term_mat, posns, term_dict, avg_doc_length, doc_lens =\
            build_index_from_tokenizer(array, tokenizer, batch_size=batch_size,
                                       truncate=truncate,
                                       data_dir=data_dir,
                                       cache_gt_than=cache_gt_than,
                                       workers=workers)

        if autowarm:
            posns.warm()

        postings = cls([], tokenizer=tokenizer, avoid_copies=avoid_copies)
        postings.term_mat = term_mat
        postings.posns = posns
        postings.term_dict = term_dict
        postings.avg_doc_length = avg_doc_length
        postings.doc_lens = doc_lens
        postings.corpus_size = len(doc_lens)
        return postings

    def _check_token_arg(self, token):
        if isinstance(token, str):
            return token
        elif isinstance(token, list) and len(token) == 1:
            return token[0]
        elif isinstance(token, list):
            return token
        else:
            raise TypeError("Expected a string or list of strings for phrases")

    def __len__(self):
        len_rval = len(self.term_mat.rows)
        return len_rval

    def copy(self):
        postings_arr = SearchIndex([], tokenizer=self.tokenizer)
        postings_arr.doc_lens = self.doc_lens.copy()
        postings_arr.term_mat = self.term_mat.copy()
        postings_arr.posns = self.posns
        postings_arr.term_dict = self.term_dict
        postings_arr.avg_doc_length = self.avg_doc_length
        postings_arr.corpus_size = self.corpus_size

        if not self.avoid_copies:
            postings_arr.posns = self.posns.copy()
            postings_arr.term_dict = self.term_dict.copy()
        return postings_arr

    def termfreqs(self, token: Union[List[str], str],
                  slop: int = 0,
                  min_posn: Optional[int] = None,
                  max_posn: Optional[int] = None) -> np.ndarray:
        token = self._check_token_arg(token)
        if isinstance(token, list):
            tfs = self._phrase_freq(token, slop=slop, min_posn=min_posn, max_posn=max_posn)
            return tfs

        try:
            term_id = self.term_dict.get_term_id(token)
            slice_of_rows = self.term_mat.rows
            if self.term_mat.subset:
                matches = np.zeros(len(self), dtype=np.float32)
                doc_ids, termfreqs = self.posns.termfreqs(term_id,
                                                          doc_ids=slice_of_rows,
                                                          min_posn=min_posn,
                                                          max_posn=max_posn)
                mask = np.isin(self.term_mat.rows, doc_ids)
                matches[mask] = termfreqs
                return matches
            else:
                doc_ids, termfreqs = self.posns.termfreqs(term_id,
                                                          doc_ids=None,
                                                          min_posn=min_posn,
                                                          max_posn=max_posn)

                # This copy to a dense numpy array is the
                # bottleneck for termfreqs
                return as_dense(doc_ids, termfreqs, len(self))
        except TermMissingError:
            return np.zeros(len(self), dtype=np.float32)

    def docfreq(self, token: str) -> int:
        if not isinstance(token, str):
            raise TypeError("Expected a string")
        # Count number of rows where the term appears
        try:
            return self.posns.docfreq(self.term_dict.get_term_id(token))
        except TermMissingError:
            return 0

    def doclengths(self) -> np.ndarray:
        return self.doc_lens

    def score(self, token: Union[str, List[str]],
              similarity: Similarity = default_bm25,
              slop: int = 0,
              min_posn: Optional[int] = None,
              max_posn: Optional[int] = None) -> np.ndarray:
        """Score each doc using a similarity function.

        Parameters
        ----------
        token : str or list of str of what to search (already tokenized)
        similarity : How to score the documents. Default is BM25.
        min_posn : int - minimum position of the term in the document, in multiples of 18
        max_posn : int - maximum position of the term in the document, in multiples of 18
        """
        # Get term freqs per token
        token = self._check_token_arg(token)

        # For expensive toknes, we compute doc freq first, so we
        # cache them in the DF cache, to let TF cache know it should be cached
        tokens_l = [token] if isinstance(token, str) else token
        all_dfs = np.asarray([self.docfreq(token) for token in tokens_l])

        tfs = self.termfreqs(token, min_posn=min_posn, max_posn=max_posn,
                             slop=slop)
        token = self._check_token_arg(token)
        doc_lens = self.doclengths()

        scores = similarity(tfs, all_dfs, doc_lens, self.avg_doc_length, self.corpus_size)
        return scores

    def positions(self, token: str, key=None) -> List[np.ndarray]:
        """Return a list of lists of positions of the given term."""
        term_id = self.term_dict.get_term_id(token)
        key = self.term_mat.rows[key] if key is not None else self.term_mat.rows
        posns = self.posns.positions(term_id, doc_ids=key)
        return posns

    def _phrase_freq(self, tokens: List[str],
                     slop=0,
                     min_posn: Optional[int] = None,
                     max_posn: Optional[int] = None) -> np.ndarray:
        if slop > 0:
            logger.warning("!! Slop is experimental and may be slow, crash, or inaccurate etc")
        try:
            # Decide how/if we need to filter doc ids
            term_ids = [self.term_dict.get_term_id(token) for token in tokens]
            phrase_freqs = self.posns.phrase_freqs(term_ids,
                                                   slop=slop,
                                                   min_posn=min_posn,
                                                   max_posn=max_posn)
            if self.term_mat.subset:
                return phrase_freqs[self.term_mat.rows]
            return phrase_freqs
        except TermMissingError:
            if self.term_mat.subset:
                return np.zeros(len(self), dtype=np.float32)
            return self.posns.empty_buffer()
