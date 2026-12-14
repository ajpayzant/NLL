"""One refresh: rebuild the lake (new results / box scores / rosters / injuries), freeze pre-game projections,
grade finished games, rebuild projections.

    python -m nll.refresh               # what the GitHub Action runs
    python -m nll.refresh --no-dump     # skip re-downloading the nllstats dump
"""
from __future__ import annotations

import sys


from . import lake, project, retro
from .paths import CURRENT_SEASON


# Pre-game saves and grading live in nll/grading.py (the freeze workflow also calls them every 30 min on game days).
from .grading import grade, snapshot  # noqa: E402,F401


def main(argv):
    lake.build(refresh_dump="--no-dump" not in argv)
    print("graded games:", grade())
    retro.build([CURRENT_SEASON])          # incremental: only games finished since the last run
    project.run()
    n = snapshot(window_h=30)        # early save for every game in the next 30h; the freeze job keeps it fresh to puck drop
    print("pre-game projections saved:", n)


if __name__ == "__main__":
    main(sys.argv[1:])
