"""Cleaning figures — the one place this section's graphs are built.

Palette, fonts, words and number style come from the neuroradiology profile, ``design/neuroradiology.py``: a copy of general
sized for Springer Neuroradiology (84 or 174 mm wide, lettering 8–10 pt, panels a, b, c).
"""
from __future__ import annotations
import textwrap
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from heavy_machinery.design.style import templated
from heavy_machinery.design.neuroradiology import ProfileStyle, prettify_level

# The manuscript's Fig 1 look: white boxes with dark outlines, pale blue phase bars and panel headers.
_INK, _NAVY, _PALE, _EDGE, _RULE = "#1a1a1a", "#2D4A66", "#E4EBF2", "#7F97AB", "#B8B8B8"


class CleaningDesign(ProfileStyle):
    _LINE, _PAD, _TEXT, _TITLE = 0.155, 0.12, 8, 9     # inches, inches, points, points

    def _box(self, ax, x, top, width, height, *, lw=0.9, fc="white", ec=_INK):
        ax.add_patch(FancyBboxPatch((x, top - height), width, height, fc=fc, ec=ec, lw=lw,
                                    boxstyle="round,pad=0,rounding_size=0.06"))

    def _flow_boxes(self, cleaning, steps):
        """Each step's n and the exclusions after it, walked through the active row-filter log in order."""
        log = cleaning.row_filter_log
        if log is None:
            raise ValueError("No row filters yet; call apply_row_filters() first.")
        log = log.loc[log["active"].astype(bool)]
        named = [name for _, _, names in steps for name in names]
        unknown = [name for name in named if name not in set(log["name"])]
        left_out = [name for name, removed in zip(log["name"], log["rows_removed"]) if removed > 0 and name not in named]
        if unknown or left_out:
            raise ValueError(f"Flowchart steps must name every row filter that removed records, once: "
                             f"unknown {unknown}, left out {left_out}")
        if named != [name for name in log["name"] if name in named]:
            raise ValueError("Flowchart steps must name the row filters in the order they were applied.")
        removed = dict(zip(log["name"], log["rows_removed"].astype(int)))
        notes = {name: str(note or name) for name, note in zip(log["name"], log["note"])}
        n, boxes = int(log["rows_before"].iloc[0]), []
        for phase, label, names in steps:
            out = [(notes[name], removed[name]) for name in names if removed[name] > 0]
            boxes.append((phase, label, n, out))
            n -= sum(k for _, k in out)
        return boxes

    def _cohort_lines(self, frame, cohort):
        """Final-cohort panel: count/n (%) per level of a category; median (IQR) of a number."""
        total, groups = len(frame), []
        for col, label in cohort.items():
            values = frame[col]
            if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
                q1, median, q3 = (float(v) for v in values.quantile([.25, .5, .75]))
                one = lambda v: f"{v:.1f}".removesuffix(".0")
                groups.append([f"Median {(label or col).lower()}: {one(median)} (IQR, {one(q1)}–{one(q3)})"])
            else:
                counts = values.value_counts(dropna=False).sort_index()
                groups.append([f"{f'{label} ' if label else ''}{'Not recorded' if pd.isna(level) else prettify_level(level, column=col)}"
                               f": {k}/{total} ({100 * k / total:.1f}%)" for level, k in counts.items()])
        return groups

    @templated
    def plot_flowchart(self, cleaning, steps=None, cohort=None, notes=None):
        """Patient flow in the manuscript's layout.

        ``steps`` lists (phase, box label, row-filter names applied after that box), top to bottom; the default is
        records identified → included. ``cohort`` (column → label) adds a final-cohort panel; ``notes`` (title → items)
        adds text panels, such as how the images were read.
        """
        log = cleaning.row_filter_log
        steps = steps or [("Identification", "Records identified", [] if log is None else list(log["name"])),
                          ("Included", "Included in the analysis", [])]
        boxes = self._flow_boxes(cleaning, steps)
        LINE, PAD = self._LINE, self._PAD
        bar_x, bar_w, main_x, main_w, side_x, side_w = 0.0, 0.27, 0.42, 1.95, 2.67, 1.95
        panels = bool(cohort or notes)
        panel_x, panel_w = 4.74, 2.06   # as wide as the page allows: "CNS WHO grade 1: 231/310 (74.5%)" fits
        width = panel_x + panel_w + 0.05 if panels else side_x + side_w + 0.05

        main = [textwrap.wrap(label, 30) for _, label, _, _ in boxes]
        main_h = [2 * PAD + LINE * (len(lines) + 1) + 0.1 for lines in main]
        side = []
        for *_, out in boxes:   # the count stays on the line of the reason's last word
            side.append([[w.replace(" ", " ") for w in textwrap.wrap(f"{note} (n = {k})", 32)]
                         for note, k in out])
        side_h = [2 * PAD + LINE * (1.4 + sum(map(len, lines))) if lines else 0 for lines in side]
        gaps = [max(0.42, side_h[i] + 0.28) for i in range(len(boxes) - 1)]

        tops, y = [], -0.05
        for i, h in enumerate(main_h):
            tops.append(y)
            y -= h + (gaps[i] if i < len(gaps) else 0)
        flow_bottom = y

        cohort_groups = self._cohort_lines(cleaning.df_rowfiltered, cohort) if cohort else []
        note_items = {title: [textwrap.wrap(item, 34) for item in items] for title, items in (notes or {}).items()}
        head = 0.3
        panel_h = []
        if cohort:
            panel_h.append(head + 2 * PAD + LINE * (sum(map(len, cohort_groups)) + 0.6 * (len(cohort_groups) - 1)))
        for items in note_items.values():
            panel_h.append(head + 2 * PAD + sum(LINE * len(w) + 0.2 for w in items) - 0.2)
        height = max(-flow_bottom, sum(panel_h) + 0.25 * max(0, len(panel_h) - 1) + 0.05) + 0.05

        with self.style_context():
            fig = plt.figure(figsize=(width, height))
            ax = fig.add_axes((0, 0, 1, 1))
            ax.set_xlim(0, width)
            ax.set_ylim(-height, 0)
            ax.set_axis_off()
            arrow = dict(arrowstyle="-|>", color=_INK, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=9)
            centre_x = main_x + main_w / 2

            # Phase bars: one per run of steps in the same phase.
            runs, start = [], 0
            for i in range(1, len(boxes) + 1):
                if i == len(boxes) or boxes[i][0] != boxes[start][0]:
                    runs.append((boxes[start][0], start, i - 1))
                    start = i
            for phase, first, last in runs:
                top = tops[first] if first == 0 else tops[first] + gaps[first - 1] / 2 - 0.04
                bottom = (tops[last] - main_h[last] if last == len(boxes) - 1
                          else tops[last] - main_h[last] - gaps[last] / 2 + 0.04)
                self._box(ax, bar_x + 0.02, top, bar_w, top - bottom, lw=0.8, fc=_PALE, ec=_EDGE)
                ax.text(bar_x + 0.02 + bar_w / 2, (top + bottom) / 2, phase, rotation=90, ha="center", va="center",
                        fontsize=self._TITLE, fontweight="bold", color=_NAVY)

            for i, ((_, _, n, out), lines) in enumerate(zip(boxes, main)):
                last = i == len(boxes) - 1
                self._box(ax, main_x, tops[i], main_w, main_h[i], lw=1.5 if last else 0.9)
                for k, line in enumerate(lines):
                    ax.text(centre_x, tops[i] - PAD - LINE * k, line, ha="center", va="top", fontsize=self._TEXT)
                ax.text(centre_x, tops[i] - PAD - LINE * len(lines) - 0.1, f"(n = {n})", ha="center", va="top",
                        fontsize=self._TEXT, fontweight="bold")
                if last:
                    continue
                bottom = tops[i] - main_h[i]
                ax.annotate("", xy=(centre_x, bottom - gaps[i]), xytext=(centre_x, bottom), arrowprops=arrow)
                if out:
                    mid = bottom - gaps[i] / 2
                    top = mid + side_h[i] / 2
                    ax.annotate("", xy=(side_x, mid), xytext=(centre_x, mid), arrowprops=arrow)
                    self._box(ax, side_x, top, side_w, side_h[i])
                    ax.text(side_x + side_w / 2, top - PAD, f"Excluded (n = {sum(k for _, k in out)})", ha="center",
                            va="top", fontsize=self._TITLE, fontweight="bold")
                    row = 1.4
                    for wrapped in side[i]:
                        for k, w in enumerate(wrapped):
                            yy = top - PAD - LINE * row
                            if k == 0:
                                ax.text(side_x + PAD, yy, "•", ha="left", va="top", fontsize=self._TEXT)
                            ax.text(side_x + PAD + 0.11, yy, w, ha="left", va="top", fontsize=self._TEXT)
                            row += 1

            # Side panels, top-aligned with the flow.
            top = -0.05

            def panel(title, body_h):
                self._box(ax, panel_x, top, panel_w, head + body_h, lw=0.9, ec=_EDGE)
                self._box(ax, panel_x, top, panel_w, head, lw=0.9, fc=_PALE, ec=_EDGE)
                ax.text(panel_x + panel_w / 2, top - head / 2, title, ha="center", va="center",
                        fontsize=self._TITLE, fontweight="bold", color=_NAVY)

            if cohort:
                panel(f"Final cohort (n = {boxes[-1][2]})", panel_h[0] - head)
                yy = top - head - PAD
                for group in cohort_groups:
                    for line in group:
                        ax.text(panel_x + PAD, yy, line, ha="left", va="top", fontsize=self._TEXT)
                        yy -= LINE
                    yy -= 0.6 * LINE
                top -= panel_h[0] + 0.25
            for j, (title, items) in enumerate(note_items.items()):
                h = panel_h[j + (1 if cohort else 0)]
                panel(title, h - head)
                yy = top - head - PAD
                for k, wrapped in enumerate(items):
                    if k:
                        ax.plot([panel_x + 0.15, panel_x + panel_w - 0.15], [yy + 0.1] * 2, color=_RULE, lw=0.5)
                    for w in wrapped:
                        ax.text(panel_x + panel_w / 2, yy, w, ha="center", va="top", fontsize=self._TEXT)
                        yy -= LINE
                    yy -= 0.2
                top -= h + 0.25

        excluded = sum(k for *_, out in boxes for _, k in out)
        title = "Flow of patients through the study"
        legend = (f"Boxes on the left follow the records from the {boxes[0][2]} identified to the {boxes[-1][2]} "
                  "patients included in every analysis. "
                  + (f"Side boxes give the {excluded} records excluded at each step, with the criterion each did not meet; "
                     "criteria were applied in the order listed, so a record failing several is counted at the first. "
                     if excluded else "No record was excluded by the current criteria. ")
                  + ("Panels on the right describe the final cohort and the imaging review." if panels else ""))
        return fig, title, legend
