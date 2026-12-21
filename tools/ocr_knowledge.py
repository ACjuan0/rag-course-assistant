# -*- coding: utf-8 -*-
"""
知识库预处理管线（一次性工具，也属于最终交付）
职责：把图片型 PDF 逐页渲染成图片 → qwen-vl-ocr 转录 → 纯文本缓存。
缓存位置：data/text_cache/<PDF名>.txt，RAG 管线只读缓存，永远不再碰 PDF。

特性
----
- 断点续跑：已有缓存文件的自动跳过（中途 Ctrl+C 重跑不重复花钱）
- 页级并发：渲染串行（pypdfium2 非线程安全），OCR 调用 4 路并发
- 失败重试：单页失败自动重试 3 次，指数退避
- 页码标记：每页文本前加【第N页】标记，供阶段5 的引用溯源使用

用法
----
    python tools/ocr_knowledge.py                # 处理知识库材料里的全部 PDF
    python tools/ocr_knowledge.py 第1章 第3章    # 只处理文件名含关键字的 PDF
"""
import base64
import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pypdfium2 as pdfium

# 本脚本在 tools/ 子目录里，要把项目根目录加进 import 搜索路径才能 import model_client
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config                    # noqa: E402
from model_client import call_vision_ocr   # noqa: E402

PDF_DIR = ROOT.parent / '知识库材料'   # 与项目同级的知识库材料文件夹
CACHE_DIR = ROOT / 'data' / 'text_cache'


def render_page_b64(pdf, page_idx):
    """渲染 PDF 的指定页为 PNG 并转 base64。渲染必须串行（pypdfium2 非线程安全）"""
    bitmap = pdf[page_idx].render(scale=config.OCR_SCALE)
    buf = io.BytesIO()
    bitmap.to_pil().save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode()


def ocr_with_retry(image_b64, tries=3):
    """单页 OCR，失败重试（网络抖动是常态，重试是最简单有效的容错）"""
    for attempt in range(1, tries + 1):
        try:
            return call_vision_ocr(image_b64)
        except Exception as e:
            if attempt == tries:
                raise RuntimeError(f'OCR 连续 {tries} 次失败: {e}') from e
            time.sleep(2 * attempt)   # 指数退避：第1次等2秒，第2次等4秒


def transcribe_pdf(pdf_path):
    """转录单个 PDF 的全部页并写入缓存文件"""
    out_path = CACHE_DIR / (pdf_path.stem + '.txt')
    if out_path.exists():
        print(f'[跳过] {pdf_path.name} 已有缓存（断点续跑）')
        return

    pdf = pdfium.PdfDocument(str(pdf_path))
    n_pages = len(pdf)
    print(f'[转录] {pdf_path.name} 共 {n_pages} 页 ...')

    # 第一步：串行渲染全部页
    images = [render_page_b64(pdf, i) for i in range(n_pages)]
    pdf.close()

    # 第二步：4 路并发 OCR
    texts = [None] * n_pages
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(ocr_with_retry, img): i for i, img in enumerate(images)}
        done = 0
        for fut in as_completed(futures):
            texts[futures[fut]] = fut.result()
            done += 1
            print(f'\r  进度 {done}/{n_pages}', end='', flush=True)
    print()

    # 第三步：拼页码标记写入缓存
    full_text = '\n\n'.join(f'【第{i + 1}页】\n{t}' for i, t in enumerate(texts))
    out_path.write_text(full_text, encoding='utf-8')
    print(f'[完成] 缓存写入 {out_path.name}（{len(full_text)} 字符）')


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    keywords = sys.argv[1:]
    pdfs = sorted(PDF_DIR.glob('*.pdf'))
    if keywords:
        pdfs = [p for p in pdfs if any(k in p.name for k in keywords)]
    if not pdfs:
        print('没有匹配的 PDF')
        return
    print(f'待处理 {len(pdfs)} 个文件，缓存目录 {CACHE_DIR}')
    for p in pdfs:
        transcribe_pdf(p)


if __name__ == '__main__':
    main()
