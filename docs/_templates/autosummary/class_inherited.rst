{{ objname | escape | underline }}

.. currentmodule:: {{ module }}

{% set documented_attrs = ['loc', 'iloc', 'at', 'iat', 'shape', 'empty', 'dimensionality', 'nan_triangle', 'style', 'age_to_age', 'cdf_', 'development', 'ibnr_', 'is_full', 'is_pattern', 'is_ultimate', 'is_val_tri', 'latest_diagonal', 'link_ratio', 'origin', 'pct_reported_'] %}
{% set hidden_attrs = attributes | reject('in', documented_attrs) | list %}

.. autoclass:: {{ objname }}
   :members:
   :inherited-members:
   :undoc-members:
   :special-members: __add__, __sub__, __mul__, __truediv__
   :exclude-members: set_fit_request, set_predict_request, set_score_request, set_transform_request{% if hidden_attrs %}, {{ hidden_attrs | join(', ') }}{% endif %}
