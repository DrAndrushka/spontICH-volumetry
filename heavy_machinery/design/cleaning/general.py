"""Cleaning figures — the one place this section's graphs are built.

Palette, fonts, words and number style come from the general profile, ``design/general.py``.
"""
from __future__ import annotations
import textwrap
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from heavy_machinery.design.style import templated
from heavy_machinery.design.general import ProfileStyle


class CleaningDesign(ProfileStyle):
    _FLOW_TITLE, _FLOW_TEXT, _FLOW_LINE, _FLOW_PAD = 9.5, 8.5, 0.19, 0.16     # points, points, inches, inches

    def _flowchart_size(self, title, lines) -> tuple[float, float]:
        """Width and height in inches of a box that just fits its text."""
        with self.style_context():
            fig = plt.figure()
            texts = [fig.text(0, 0, title, fontsize=self._FLOW_TITLE, fontweight="bold"),
                     *(fig.text(0, 0, line, fontsize=self._FLOW_TEXT) for line in lines)]
            widest = max(t.get_window_extent().width for t in texts) / fig.dpi
            plt.close(fig)
        return widest + 2 * self._FLOW_PAD, 2 * self._FLOW_PAD + 0.2 + self._FLOW_LINE * len(lines)

    def _flowchart_box(self, ax, x, top, size, title, lines, colour, *, centred=True) -> None:
        """A rounded box with a bold first line, sized to its text."""
        width, height = size
        ax.add_patch(FancyBboxPatch((x, top - height), width, height, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc=mpl.colors.to_rgba(colour, 0.35), ec=colour, lw=0.7))
        at, ha = (x + width / 2, "center") if centred else (x + self._FLOW_PAD, "left")
        ax.text(at, top - self._FLOW_PAD, title, ha=ha, va="top", fontsize=self._FLOW_TITLE, fontweight="bold")
        for k, line in enumerate(lines):
            ax.text(at, top - self._FLOW_PAD - 0.24 - self._FLOW_LINE * k, line, ha=ha, va="top", fontsize=self._FLOW_TEXT)

    @templated
    def plot_flowchart(self, cleaning):
        """Patient flow: records in the file → (side box: each exclusion, in the order applied) → included."""
        latte, lake, sage, oat, mist, mauve, birch, espresso = self.ROLES
        flow = cleaning._flow()
        reasons = []
        for reason, k in flow["exclusions"]:
            # The count stays on the line of the reason's last word.
            wrapped = [w.replace("\u00a0", " ") for w in textwrap.wrap(f"{reason}\u00a0(n\u00a0=\u00a0{k})", 46)]
            reasons += ["• " + wrapped[0], *("   " + w for w in wrapped[1:])]
        boxes = [("Records identified", [f"n = {flow['identified']}"]),
                 ("Included in the analysis", [f"n = {flow['included']}"]),
                 (f"Excluded (n = {sum(k for _, k in flow['exclusions'])})", reasons)]
        (w1, h1), (w2, h2), side = (self._flowchart_size(*b) for b in boxes)
        main = (max(w1, w2), max(h1, h2))
        left, gap = 0.1, 0.3
        right = left + main[0] + 0.45
        between = max(side[1] + 2 * gap, 0.9) if reasons else 0.7
        height = 0.1 + main[1] + between + main[1] + 0.1
        width = (right + side[0] if reasons else left + main[0]) + 0.1
        fig = plt.figure(figsize=(width, height))
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set_xlim(0, width)
        ax.set_ylim(-height, 0)
        ax.set_axis_off()
        arrow = dict(arrowstyle="-|>", color="0.35", lw=0.7, shrinkA=0, shrinkB=0, mutation_scale=8)
        middle, start = left + main[0] / 2, -0.1 - main[1]
        end = start - between
        self._flowchart_box(ax, left, -0.1, main, *boxes[0], birch)
        ax.annotate("", xy=(middle, end), xytext=(middle, start), arrowprops=arrow)
        self._flowchart_box(ax, left, end, main, *boxes[1], birch)
        if reasons:
            centre = (start + end) / 2
            ax.annotate("", xy=(right, centre), xytext=(middle, centre), arrowprops=arrow)
            self._flowchart_box(ax, right, centre + side[1] / 2, side, *boxes[2], latte, centred=False)
        title = "Flow of patients through the study"
        legend = (f"Top box, all records in the data file (n = {flow['identified']}). "
                  + ("Side box, the criterion each excluded record did not meet, with its count; criteria were applied "
                     "in the order listed, so a record failing several is counted at the first. " if reasons
                     else "No record was excluded by the current criteria. ")
                  + f"Bottom box, the {flow['included']} patients included in every analysis.")
        return fig, title, legend
