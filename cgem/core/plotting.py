"""Optional plotting utilities for CGEM."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .cgem import CGEM


def plot_convergence(
    model: "CGEM",
    *,
    ax=None,
    metrics: tuple[str, ...] = ("rmse", "rsq"),
    **kwargs: Any,
):
    """
    Plot RMSE and/or R² over training epochs.

    Requires matplotlib (``pip install "cgem[viz]"`` or ``pip install matplotlib``).

    Returns
    -------
    matplotlib.axes.Axes or tuple of Axes
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "plot_convergence requires matplotlib. Install with: pip install matplotlib"
        ) from exc

    report = model.convergence_report()
    if not report.get("fitted"):
        raise RuntimeError("Model has not been fit.")

    epochs = list(range(1, report["epochs_run"] + 1))
    if ax is None:
        fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4), squeeze=False)
        axes = axes[0]
    else:
        axes = [ax] if not isinstance(ax, (list, tuple)) else ax

    titles = {"rmse": "RMSE", "rsq": "R²"}
    for axis, metric in zip(axes, metrics):
        values = report.get(f"{metric}_history", [])
        axis.plot(epochs, values, marker="o", **kwargs)
        axis.set_xlabel("Epoch")
        axis.set_title(titles.get(metric, metric.upper()))
        axis.grid(True, alpha=0.3)

    plt.tight_layout()
    return axes[0] if len(axes) == 1 else tuple(axes)
