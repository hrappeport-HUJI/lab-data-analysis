"""Counting engines.  Importing this package registers the built-in engine."""

from bacounter.counting.base import CountingMethod, available_methods, get_method, register_method
from bacounter.counting import classical  # noqa: F401  (registers "classical")

__all__ = ["CountingMethod", "available_methods", "get_method", "register_method"]
