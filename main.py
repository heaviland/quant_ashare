# -*- coding: utf-8 -*-
"""命令行入口。实际的五步流程在 run_pipeline.py。"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_pipeline import parse_args, run_pipeline, _config_from_args
from quant.data_pipeline import parse_codes


if __name__ == "__main__":
    args = parse_args()
    try:
        run_pipeline(
            _config_from_args(args),
            demo=args.demo,
            refresh=args.refresh,
            skip_fetch=args.skip_fetch,
            run_checks=not args.no_checks,
            codes=parse_codes(args.codes) if args.codes else None,
        )
    except Exception:
        logging.getLogger("quant.pipeline").exception("管线失败")
        raise
