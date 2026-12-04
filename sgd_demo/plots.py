import inspect

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.colors import LinearSegmentedColormap

SGD_COLOR, GD_COLOR = "#257de0", "#f47230"
INK, INK_2, GRID = "#191919", "#666666", "#e8e8e8"
SURFACE = LinearSegmentedColormap.from_list("surface", ["#ffffff", "#eeeeee", "#c8c8c8", "#9a9a9a"])
BOX = dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9)


def use_style():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlepad": 12, "axes.labelsize": 11, "axes.labelcolor": INK_2, "axes.edgecolor": "#bdbdbd",
        "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "xtick.color": INK_2,
        "ytick.color": INK_2, "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
        "legend.fontsize": 10, "text.color": INK, "lines.linewidth": 2, "figure.titlesize": 15,
        "figure.titleweight": "bold", "animation.embed_limit": 60,
    })


def show_source(*fns):
    from IPython.display import Markdown, display
    display(Markdown("```python\n" + "\n\n".join(inspect.getsource(f) for f in fns) + "```"))


def show_animation(anim, dpi=120):
    from IPython.display import HTML, display
    with mpl.rc_context({"savefig.dpi": dpi}):
        display(HTML(anim.to_jshtml()))


def show_table(rows):
    from IPython.display import HTML, display
    columns = list(rows[0])
    head = "".join(f"<th>{c}</th>" for c in columns)
    body = "".join("<tr>" + "".join(f"<td>{r[c]}</td>" for c in columns) + "</tr>" for r in rows)
    style = ("<style>.t{border-collapse:collapse;font-size:14px;margin:6px 0}"
             ".t th{text-align:left !important;padding:6px 22px 6px 0;border-bottom:2px solid #191919;font-weight:600}"
             ".t td{text-align:left !important;padding:6px 22px 6px 0;border-bottom:1px solid #e8e8e8;"
             "font-variant-numeric:tabular-nums}</style>")
    display(HTML(f"{style}<table class='t'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"))


def rolling_median(values, window):
    if len(values) < window:
        return values
    medians = np.median(np.lib.stride_tricks.sliding_window_view(values, window), axis=1)
    return np.r_[np.full(window - 1, np.nan), medians]


def _plot_sgd(ax, x, y, window_steps, save_every, zorder=3):
    window = max(1, window_steps // save_every)
    ax.plot(x, y, color=SGD_COLOR, lw=0.6, alpha=0.25, zorder=zorder)
    return ax.plot(x, rolling_median(y, window), color=SGD_COLOR, lw=2, zorder=zorder + 1,
                   label=f"SGD (median of last {window_steps:,} steps)")[0]


# Test case 1

BASE_RANGE, RATE_RANGE = (-0.5, 7.5), (-0.4, 5.4)


def _bowl_surface(ax, objective):
    B, W = np.meshgrid(np.linspace(*BASE_RANGE, 240), np.linspace(*RATE_RANGE, 240))
    grid = np.column_stack([B.ravel(), W.ravel()])
    rel = (objective.gap(grid) / objective.f_star).reshape(B.shape)
    levels = np.linspace(np.log10(1e-3), np.log10(rel.max()), 15)
    ax.contourf(B, W, np.log10(rel + 1e-3), levels=levels, cmap=SURFACE, extend="both")
    ax.contour(B, W, np.log10(rel + 1e-3), levels=levels, colors="#8a8a8a", linewidths=0.5, alpha=0.6)
    b_star, w_star = objective.w_star
    ax.plot(0, 0, "o", ms=9, mfc="white", mec=INK, mew=1.6, zorder=8)
    ax.annotate("start", (0, 0), xytext=(8, 6), textcoords="offset points", fontsize=10)
    ax.plot(b_star, w_star, "*", ms=17, color=INK, mec="white", mew=1, zorder=9)
    ax.annotate(f"minimum\n\\${b_star:.2f} + \\${w_star:.2f} per mile", (b_star, w_star), xytext=(-14, -34),
                textcoords="offset points", ha="right", fontsize=10, fontweight="bold", bbox=BOX)
    ax.set(xlim=BASE_RANGE, ylim=RATE_RANGE, xlabel="base fare  b  ($)", ylabel="price per mile  w  ($)")
    ax.grid(False)


def _bowl_curves(res):
    n = res.n
    sgd_passes = np.arange(len(res.sgd_path)) * res.sgd_save_every / n
    gd_passes = np.arange(len(res.gd_path), dtype=float)
    f = res.objective.f_star
    return (sgd_passes, res.objective.gap(res.sgd_path) / f * 100, gd_passes, res.objective.gap(res.gd_path) / f * 100)


def _bowl_axes(title):
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw=dict(width_ratios=[1.05, 1]),
                                      layout="constrained")
    fig.suptitle(title)
    return fig, left, right


def _style_progress(ax, xmax):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-6, xmax)
    ax.set_ylim(1e-4, 3e3)
    ax.set_xlabel("passes over the 8.1M training trips  (log)")
    ax.set_ylabel("error above the minimum  (% of F*, log)")
    ax.set_title("Error by amount of data processed")


def animate_bowl(res, frames=72, interval=90):
    sgd_x, sgd_y, gd_x, gd_y = _bowl_curves(res)
    n = res.n
    fig, left, right = _bowl_axes("Test case 1: fare = b + w * miles")
    _bowl_surface(left, res.objective)
    left.set_title("Loss surface and parameter paths")
    _style_progress(right, gd_x[-1] * 1.5)
    sgd_trail, = left.plot([], [], color=SGD_COLOR, lw=1.1, zorder=5, label="SGD with 1 trip per step")
    gd_trail, = left.plot([], [], "-o", color=GD_COLOR, ms=3.5, lw=1.4, mec="white", mew=0.5, zorder=6,
                          label="Full-batch GD with all trips per step")
    sgd_dot, = left.plot([], [], "o", color=SGD_COLOR, ms=9, mec="white", mew=1.2, zorder=10)
    gd_dot, = left.plot([], [], "o", color=GD_COLOR, ms=9, mec="white", mew=1.2, zorder=10)
    sgd_raw, = right.plot([], [], color=SGD_COLOR, lw=0.6, alpha=0.25)
    sgd_median = rolling_median(sgd_y[1:], max(1, 2_000 // res.sgd_save_every))
    sgd_line, = right.plot([], [], color=SGD_COLOR, lw=2, label="SGD (median of last 2,000 steps)")
    gd_line, = right.plot([], [], "-o", color=GD_COLOR, ms=3.5, mec="white", mew=0.5, lw=1.6, label="Full-batch GD")
    cursor = right.axvline(1e-6, color=INK_2, lw=0.8, ls=":")
    counter = left.text(0.98, 0.04, "", transform=left.transAxes, ha="right", fontsize=11, fontweight="bold", bbox=BOX)
    left.legend(loc="lower right", bbox_to_anchor=(1, 0.1), frameon=True, framealpha=0.9, edgecolor="none")
    right.legend(loc="lower left")
    examples = np.logspace(0, np.log10(gd_x[-1] * n), frames)

    def update(frame):
        seen = examples[frame]
        s = min(int(seen // res.sgd_save_every), len(res.sgd_path) - 1)
        g = min(int(seen // n), len(res.gd_path) - 1)
        sgd_trail.set_data(res.sgd_path[:s + 1, 0], res.sgd_path[:s + 1, 1])
        gd_trail.set_data(res.gd_path[:g + 1, 0], res.gd_path[:g + 1, 1])
        sgd_dot.set_data([res.sgd_path[s, 0]], [res.sgd_path[s, 1]])
        gd_dot.set_data([res.gd_path[g, 0]], [res.gd_path[g, 1]])
        sgd_raw.set_data(sgd_x[1:s + 1], sgd_y[1:s + 1])
        sgd_line.set_data(sgd_x[1:s + 1], sgd_median[:s])
        gd_line.set_data(gd_x[1:g + 1], gd_y[1:g + 1])
        cursor.set_xdata([seen / n])
        counter.set_text(f"{seen:,.0f} trips processed ({seen / n:.3g} passes)")
        return sgd_trail, gd_trail, sgd_dot, gd_dot, sgd_raw, sgd_line, gd_line, cursor, counter

    anim = FuncAnimation(fig, update, frames=frames, interval=interval, blit=False)
    plt.close(fig)
    return anim


# Test case 2

def plot_tradeoff(res):
    fig, ax = plt.subplots(figsize=(13.5, 5.2), layout="constrained")
    sgd_x, sgd_y = res.sgd_passes[1:], res.sgd_gap[1:] * 100
    gd_x, gd_y = res.gd_passes[1:], np.maximum(res.gd_gap[1:] * 100, 1e-9)
    _plot_sgd(ax, sgd_x, sgd_y, 50_000, int(round(res.sgd_passes[1] * res.n)))
    ax.plot(gd_x, gd_y, "-o", color=GD_COLOR, ms=4.5, mec="white", mew=0.6, lw=1.8, label="Full-batch GD with all trips per step")
    ax.axhline(1, color=INK, lw=1, ls="--")
    ax.annotate("1% target", (sgd_x[0], 1), xytext=(2, 6), textcoords="offset points", fontsize=10)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(f"passes over the {res.n / 1e6:.1f}M training trips  (log)")
    ax.set_ylabel("error above the minimum  (% of F*, log)")
    ax.set_ylim(1e-7, 1e4)
    ax.legend(loc="lower left")
    ax.set_title("Test case 2: fare = b + w1 * distance + w2 * duration")
    return fig


# Scaling

def plot_scaling(rows):
    n = np.array([r["n"] for r in rows])
    sgd_t = np.array([r["sgd_seconds"] for r in rows])
    gd_t = np.array([r["gd_seconds"] for r in rows])
    fig, ax = plt.subplots(figsize=(13.5, 5.2), layout="constrained")
    ax.plot(n, gd_t * 1e3, "-o", color=GD_COLOR, ms=8, mec="white", mew=1.2, label="Full-batch GD")
    ax.plot(n, sgd_t * 1e3, "-o", color=SGD_COLOR, ms=8, mec="white", mew=1.2, label="SGD")
    for t, c in [(gd_t, GD_COLOR), (sgd_t, SGD_COLOR)]:
        ax.annotate(f"{t[-1] * 1e3:,.0f} ms", (n[-1], t[-1] * 1e3), xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=11, fontweight="bold")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(n, [f"{v / 1e6:.1f}M" if v >= 1e6 else f"{v / 1e3:.0f}k" for v in n])
    ax.minorticks_off()
    ax.set_xlabel("training trips  n  (log)")
    ax.set_ylabel("time to reach 1% of F*  (ms, log)")
    ax.legend(loc="upper left")
    ax.set_title("Time to reach 1% of F* by number of training trips")
    return fig


# April 2024 predictions

def plot_fares(res):
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw=dict(width_ratios=[1, 1.15]),
                                      layout="constrained")
    shade = LinearSegmentedColormap.from_list("blues", ["#e6f1fb", "#6aabf1", "#0e3d7e"])
    hb = left.hexbin(res.actual, res.predicted, gridsize=70, extent=(0, 100, 0, 100), bins="log", cmap=shade, mincnt=1)
    left.plot([0, 100], [0, 100], color=INK, lw=1, ls="--")
    left.set(xlim=(0, 100), ylim=(0, 100), xlabel="actual fare ($)", ylabel="predicted fare ($)")
    left.set_title(f"Predicted and actual fares for {len(res.actual) / 1e6:.1f}M trips")
    left.grid(False)
    cbar = fig.colorbar(hb, ax=left, shrink=0.8, pad=0.02)
    cbar.set_label("trips (log)", color=INK_2)
    cbar.outline.set_visible(False)
    errors = res.predicted - res.actual
    right.hist(errors, bins=np.linspace(-6, 6, 97), color=SGD_COLOR, alpha=0.85)
    right.axvline(0, color=INK, lw=0.8)
    right.set(xlim=(-6, 6), xlabel="prediction error ($)", ylabel="trips")
    right.set_title(f"Prediction error with a mean absolute error of \\${res.mae:.2f}")
    right.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v / 1e3:,.0f}k" if v else "0"))
    fig.suptitle("April 2024 predictions")
    return fig
