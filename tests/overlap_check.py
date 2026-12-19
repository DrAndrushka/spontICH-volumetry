"""Find overlaps in a drawn figure: text on text, text or key on data, text across a plot frame.

Used by the autouse fixture in ``conftest.py``: every figure a test draws is checked before it closes.
Allowed on purpose: a label that sits wholly inside one bar or tile (it names that tile), data that
matplotlib clips outside the plot area, and full-width background bands.
"""
import numpy as np
from matplotlib.collections import PathCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text


def _all_axes(fig):
    return list(fig.axes) + [c for ax in fig.axes for c in ax.child_axes]


def _texts(fig):
    """Every drawn, non-empty text with its box; tick labels outside the view are never drawn."""
    r = fig.canvas.get_renderer()
    skip = set()
    for ax in _all_axes(fig):
        if not (ax.get_visible() and ax.axison):   # a hidden or axis-off panel draws no tick labels
            skip |= {id(t) for axis in (ax.xaxis, ax.yaxis) for tick in axis.majorTicks + axis.minorTicks
                     for t in (tick.label1, tick.label2)}
        for axis in (ax.xaxis, ax.yaxis):
            drawn = {id(lab) for tk in axis._update_ticks() for lab in (tk.label1, tk.label2)}
            for tick in list(axis.majorTicks) + list(axis.minorTicks):
                skip |= {id(t) for t in (tick.label1, tick.label2) if id(t) not in drawn}
    out = []
    for t in fig.findobj(lambda a: isinstance(a, Text) and a.get_visible()):
        if id(t) in skip or not t.get_text().strip() or (t.axes is not None and not t.axes.get_visible()):
            continue
        skip.add(id(t))
        bb = t.get_window_extent(r)
        if bb.width > 0:
            out.append((t, bb))
    return out


def _data(ax):
    """(tile box or None, display points) for each data line, marker set and bar, clipped to the plot."""
    view = ax.bbox
    out = []
    for a in ax.get_children():
        if not a.get_visible() or a is ax.get_legend():
            continue
        tile = None
        if isinstance(a, Line2D):
            xy = a.get_transform().transform(np.column_stack(a.get_data()).astype(float))
            xy = xy[np.isfinite(xy).all(axis=1)]
            if a.get_linestyle() not in ("None", "", " ") and len(xy) > 1:
                xy = np.vstack([np.linspace(p, q, 12) for p, q in zip(xy[:-1], xy[1:])])
        elif isinstance(a, PathCollection):
            xy = a.get_offset_transform().transform(a.get_offsets())
        elif isinstance(a, Rectangle) and a.get_alpha() != 0 and a is not ax.patch:
            tile = a.get_window_extent()
            if tile.width >= .95 * view.width or tile.height >= .95 * view.height:
                continue  # a background band (axhspan/axvspan), not data
            gx, gy = np.meshgrid(np.linspace(tile.x0, tile.x1, 8), np.linspace(tile.y0, tile.y1, 8))
            xy = np.column_stack([gx.ravel(), gy.ravel()])
        else:
            continue
        keep = ((xy[:, 0] >= view.x0) & (xy[:, 0] <= view.x1) & (xy[:, 1] >= view.y0) & (xy[:, 1] <= view.y1))
        if keep.any():
            out.append((tile, xy[keep]))
    return out


def _hits(bb, data, pad):
    """Data points inside ``bb`` (grown by ``pad`` px), ignoring a tile that wholly holds ``bb``."""
    n = 0
    for tile, pts in data:
        if tile is not None and tile.x0 <= bb.x0 and bb.x1 <= tile.x1 and tile.y0 <= bb.y0 and bb.y1 <= tile.y1:
            continue  # a label on its own bar or tile
        n += int(((pts[:, 0] > bb.x0 - pad) & (pts[:, 0] < bb.x1 + pad) &
                  (pts[:, 1] > bb.y0 - pad) & (pts[:, 1] < bb.y1 + pad)).sum())
    return n


def report(fig):
    """Every overlap as a readable line; empty means clean."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    problems = []
    texts = _texts(fig)
    for i, (a, ab) in enumerate(texts):
        for b, bb in texts[i + 1:]:
            if ab.padded(2).overlaps(bb):
                problems.append(f"text '{a.get_text()[:30]}' touches text '{b.get_text()[:30]}'")
    for ax in _all_axes(fig):
        data = _data(ax)
        for t in ax.texts:
            if t.get_visible() and t.get_text().strip():
                n = _hits(t.get_window_extent(r), data, pad=2)
                if n:
                    problems.append(f"text '{t.get_text()[:30]}' sits on {n} data points")
        frame = ax.get_window_extent(r)
        for t, tb in texts:
            inside = (tb.x0 >= frame.x0 - 1 and tb.x1 <= frame.x1 + 1 and
                      tb.y0 >= frame.y0 - 1 and tb.y1 <= frame.y1 + 1)
            if tb.overlaps(frame) and not inside:
                problems.append(f"text '{t.get_text()[:30]}' crosses a plot frame")
        leg = ax.get_legend()
        if leg is not None:
            n = _hits(leg.get_window_extent(r), data, pad=4)
            if n:
                problems.append(f"key sits on {n} data points")
    return list(dict.fromkeys(problems))
