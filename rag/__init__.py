# -*- coding: utf-8 -*-
"""
RAG 检索层
建库数据流：text_cache/*.txt → 按页解析 → 切块 → 嵌入向量 → SQLite 缓存
提问数据流：问题向量 vs 全部块向量 → 余弦 Top-K → 命中块
"""
import re
import sqlite3
from pathlib import Path

import numpy as np

import config
from model_client import embed_batch

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / 'data' / 'text_cache'
DB_PATH = ROOT / 'data' / 'vectors.db'

PAGE_RE = re.compile(r'【第(\d+)页】\n?')


# ---------- 1. 读取缓存文本并按页解析 ----------
def load_pages():
    """把 text_cache 下所有 txt 解析成 [(文档名, 页码, 页文本)]

    re.split 用捕获组时，结果里会夹着组的内容：
    [前导文本, 页码1, 正文1, 页码2, 正文2, ...] —— 所以步进 2 取页码和正文
    """
    pages = []
    for txt in sorted(CACHE_DIR.glob('*.txt')):
        parts = PAGE_RE.split(txt.read_text(encoding='utf-8'))
        for i in range(1, len(parts) - 1, 2):
            body = parts[i + 1].strip()
            if body:
                pages.append((txt.stem, int(parts[i]), body))
    return pages


# ---------- 2. 切块 ----------
def make_chunks(pages):
    """PPT 一页天然是一个主题 → 优先整页一块；超长页二次切分（含重叠）

    块的三元组 (文档名, 页码, 文本)：后两项就是阶段5引用溯源的元数据
    """
    chunks = []
    for doc, page_no, body in pages:
        if len(body) <= config.CHUNK_SIZE:
            chunks.append((doc, page_no, body))
            continue
        start = 0
        while start < len(body):
            piece = body[start:start + config.CHUNK_SIZE].strip()
            if len(piece) >= 30:          # 过滤切分产生的尾部碎块
                chunks.append((doc, page_no, piece))
            start += config.CHUNK_SIZE - config.CHUNK_OVERLAP
    return chunks


# ---------- 3. 全量向量化 ----------
def embed_texts(texts):
    """按批 10 条循环调用嵌入接口（DashScope 单批上限 10 条）"""
    embs = []
    total = (len(texts) + 9) // 10
    for i in range(0, len(texts), 10):
        embs.extend(embed_batch(texts[i:i + 10]))
        print(f'\r  嵌入进度 {i // 10 + 1}/{total} 批', end='', flush=True)
    print()
    return np.array(embs, dtype=np.float32)


# ---------- 4. SQLite 向量缓存 ----------
def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        'CREATE TABLE IF NOT EXISTS chunks ('
        'id INTEGER PRIMARY KEY AUTOINCREMENT, '
        'doc TEXT, page INTEGER, text TEXT, embedding BLOB)')
    return conn


def save_index(chunks, embs):
    """向量以 float32 二进制存 BLOB：比存 JSON 文本省 90% 空间，读回零解析成本"""
    conn = _connect()
    conn.execute('DELETE FROM chunks')
    conn.executemany(
        'INSERT INTO chunks (doc, page, text, embedding) VALUES (?,?,?,?)',
        [(d, p, t, e.astype(np.float32).tobytes())
         for (d, p, t), e in zip(chunks, embs)])
    conn.commit()
    conn.close()


def load_index():
    """从 SQLite 加载 (块列表, 向量矩阵)。库为空返回 ([], None)

    向量矩阵形状 = (块数, 维度)，一行一个块——检索时矩阵运算一次算完全部相似度
    """
    conn = _connect()
    rows = conn.execute('SELECT doc, page, text, embedding FROM chunks').fetchall()
    conn.close()
    if not rows:
        return [], None
    chunks = [(d, p, t) for d, p, t, _ in rows]
    embs = np.array([np.frombuffer(b, dtype=np.float32) for *_, b in rows])
    return chunks, embs


def build_index():
    """全量构建：读缓存 → 切块 → 向量化 → 落库（一次性工作，幂等可重跑）"""
    chunks = make_chunks(load_pages())
    print(f'切块完成：{len(chunks)} 块')
    embs = embed_texts([t for _, _, t in chunks])
    save_index(chunks, embs)
    print(f'索引已写入 {DB_PATH.name}，共 {len(chunks)} 块，向量维度 {embs.shape[1]}')


# ---------- 5. 检索 ----------
def cosine_topk(q_emb, emb_matrix, k):
    """余弦相似度 Top-K（实验四同款公式，向量化到矩阵运算）

    先各自归一化（除以自己的模长），之后 M @ q 就是纯余弦值
    """
    q = q_emb / (np.linalg.norm(q_emb) + 1e-10)
    m = emb_matrix / (np.linalg.norm(emb_matrix, axis=1, keepdims=True) + 1e-10)
    sims = m @ q
    order = np.argsort(sims)[::-1][:k]
    return order, sims[order]


def search(question, chunks, embs):
    """检索主入口：返回 [(块下标, 相似度)]，低于阈值的块丢弃

    阈值过滤是防幻觉第一道闸：没有任何块达标 → 上层直接拒答，不浪费模型调用
    """
    if embs is None or not chunks:
        return []
    q_emb = np.array(embed_batch([question])[0], dtype=np.float32)
    order, sims = cosine_topk(q_emb, embs, config.TOP_K)
    return [(int(i), float(s)) for i, s in zip(order, sims) if s >= config.SIM_THRESHOLD]
