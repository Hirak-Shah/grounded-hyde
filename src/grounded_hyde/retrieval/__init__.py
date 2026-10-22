"""Sparse, dense and hybrid first-stage retrieval.

A *run* everywhere in this package is ``{query_id: {doc_id: score}}``, the format
ir_measures evaluates directly.
"""

Run = dict[str, dict[str, float]]
