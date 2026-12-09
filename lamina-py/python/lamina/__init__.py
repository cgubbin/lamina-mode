"""Continuous planar electromagnetic modelling and modal analysis."""
from . import _native
from ._fp import _execute_api as _execute_api
_native._with_ieee(_execute_api, (globals(),), None)
