# -*- coding: utf-8 -*-
"""一次性建库工具：把 text_cache 的文本切块、向量化并写入 data/vectors.db"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rag  # noqa: E402

if __name__ == '__main__':
    rag.build_index()
