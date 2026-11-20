#!/usr/bin/env python3
"""Run the copied CPU plotter and record rendered figure text without changing it."""
import json
import os
from pathlib import Path
import runpy
import sys

from matplotlib.figure import Figure
from matplotlib.text import Text

script = Path(sys.argv[1])
audit_path = Path(os.environ["SWEEP_TEXT_AUDIT_PATH"])
original_savefig = Figure.savefig
records = []


def audited_savefig(self, fname, *args, **kwargs):
    texts = [
        item.get_text()
        for item in self.findobj(match=Text)
        if item.get_visible() and item.get_text()
    ]
    record = {
        "output": str(fname),
        "visible_texts": list(dict.fromkeys(texts)),
        "legends": [
            [t.get_text() for t in ax.get_legend().get_texts()]
            for ax in self.axes
            if ax.get_legend() is not None
        ],
        "has_sircl_visible_text": any("sircl" in t.lower() for t in texts),
        "has_lowercase_wander_visible_text": any("wander" in t for t in texts),
        "figure_size_inches": self.get_size_inches().tolist(),
        "savefig_kwargs": kwargs,
        "line_data": [
            {
                "axis_index": i,
                "label": line.get_label(),
                "x": [float(v) for v in line.get_xdata()],
                "y": [float(v) for v in line.get_ydata()],
            }
            for i, ax in enumerate(self.axes)
            for line in ax.get_lines()
        ],
    }
    result = original_savefig(self, fname, *args, **kwargs)
    records.append(record)
    temporary = audit_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps({"figures": records}, ensure_ascii=False, indent=2) + "\n"
    )
    temporary.replace(audit_path)
    return result


Figure.savefig = audited_savefig
sys.argv = [str(script)] + sys.argv[2:]
runpy.run_path(str(script), run_name="__main__")
