"""Pytest configuration for the pyMannKendall workspace.

The shipped test suite (tests/test_pymannkendall.py) uses the NumPy scalar
alias ``np.float`` which was deprecated in NumPy 1.20 and removed in NumPy
1.24.  The runtime environment ships NumPy 2.x, so restore that alias as the
builtin ``float`` before test modules are collected.  The new tie-corrected
effect tests do not use this alias.

This shim is intentionally minimal and does not change any numerical behavior:
``np.float`` was always exactly the builtin ``float``.
"""

import numpy as np

# The shipped tests use the removed ``np.float`` alias; it was always the
# builtin ``float``.  Restore just that alias so the legacy suite collects on
# NumPy >= 1.24 (the new feature code uses no deprecated aliases).
if not hasattr(np, "float"):
    np.float = float
