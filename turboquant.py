#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TurboQuant reproduction harness for Qwen/Qwen3.6-27B.

The implementation now lives in the `turboquant` package. This script remains
the stable CLI entrypoint for backward-compatible launches such as:

    python3 turboquant.py --suite all --out_dir runs/example
"""

# Local application imports
from turboquant import main


if __name__ == "__main__":
    main()
