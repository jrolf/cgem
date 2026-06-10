"""
Backward-compatible re-exports.

Legacy notebooks imported from cgem.models; new code should use `from cgem import CGEM`.
"""

from .core.cgem import CGEM
from .core.metrics import calc_r2, calc_rmse
from .io import (
    ensure_path,
    export_model,
    get_files,
    get_path,
    import_model,
    read_github_csv,
    read_json,
    try_get_default,
    write_json,
)

# Deprecated: pre-0.2 notebooks set cgem.models.tparams globally.
tparams = None
