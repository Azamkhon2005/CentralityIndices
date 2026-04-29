from __future__ import annotations


class CentralityError(Exception):
    """Base class for all library errors."""


class InvalidGraphError(CentralityError):
    """Matrix W is invalid (not square, negative weights, wrong type, etc.)."""


class InvalidVertexError(CentralityError):
    """Vertex index is out of range or has wrong type."""


class InvalidQuotaError(CentralityError):
    """Quota q is invalid (negative, wrong type, etc.)."""


class InvalidParameterError(CentralityError):
    """Parameter k or restrict_to_in_neighbors has an invalid value."""
