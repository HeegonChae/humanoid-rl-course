# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Deprecated thin wrapper.

Terrain switching lives in ``play.py`` via ``--terrain flat|slope|rough``.
This file keeps the old entry point working for existing notes/scripts.
"""

import runpy
import sys
from pathlib import Path

# Rewrite legacy --terrain_type to --terrain if someone used the course name
argv = []
for arg in sys.argv[1:]:
    if arg.startswith("--terrain_type="):
        argv.append("--terrain=" + arg.split("=", 1)[1])
    elif arg == "--terrain_type":
        argv.append("--terrain")
    else:
        argv.append(arg)
sys.argv = [str(Path(__file__).with_name("play.py"))] + argv

runpy.run_path(str(Path(__file__).with_name("play.py")), run_name="__main__")
