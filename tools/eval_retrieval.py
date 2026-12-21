# -*- coding: utf-8 -*-
"""
检索评测脚本（阶段7）
职责：对评测集逐题检索，输出阈值扫描表（命中率/误伤率），支撑 SIM_THRESHOLD 的科学选值。

指标定义
--------
- Hit@3：top-3 命中（文档名匹配且页码±1内）的题目占比
- MRR：首个命中块排名倒数（1/排名）的均值，衡量"对的块排得多靠前"
- 误伤拒答数：有答案的题，因所有块低于阈值而被拒答的次数（越少越好）
- 无答案正确拒答数：无答案题被正确拒绝的次数（越多越好）

用法：python tools/eval_retrieval.py（需先启动过 tools/build_index.py）
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import rag  # noqa: E402
from model_client import embed_batch  # noqa: E402

THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(11)]  # 0.10 ~ 0.60
PAGE_TOLERANCE = 1   # 页码 ±1 内视为命中（块跨页有重叠）


def main():
    eval_path = ROOT / 'data' / 'eval_set.json'
    cases = json.loads(eval_path.read_text(encoding='utf-8'))['cases']
    chunks, embs = rag.load_index()
    if not chunks:
        print('知识索引为空，请先运行 python tools/build_index.py')
        return
    print(f'知识库 {len(chunks)} 块，评测 {len(cases)} 题（其中 '
          f'{sum(1 for c in cases if c.get("no_answer"))} 题无答案）')

    # 一次性批量向化全部问题（≤10条/批）
    questions = [c['question'] for c in cases]
    qembs = []
    for i in range(0, len(questions), 10):
        qembs.extend(embed_batch(questions[i:i + 10]))
    qembs = np.array(qembs, dtype=np.float32)

    # 预计算：归一化块矩阵，再逐题算相似度排序
    m_norm = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-10)
    per_q = []
    for i, c in enumerate(cases):
        q = qembs[i] / (np.linalg.norm(qembs[i]) + 1e-10)
        sims = m_norm @ q
        order = np.argsort(sims)[::-1]
        exp = c.get('expect')
        hit_rank = None   # 全排序中首个命中的排名（1起）
        if exp:
            for rank, idx in enumerate(order, 1):
                doc, page, _ = chunks[idx]
                if exp['doc'] in doc and abs(page - exp['page']) <= PAGE_TOLERANCE:
                    hit_rank = rank
                    break
        per_q.append({'case': c, 'sims': sims, 'order': order,
                      'best_score': float(sims[order[0]]), 'hit_rank': hit_rank})

    # 逐题明细（诊断未命中的题）
    print('\n===== 逐题明细（阈值0.3，与线上一致） =====')
    for p in per_q:
        c = p['case']
        if c.get('no_answer'):
            print(f"  [无答案] {c['question']}  best={p['best_score']:.4f}")
            continue
        exp = c['expect']
        passed = [idx for idx in p['order'] if p['sims'][idx] >= 0.3][:3]
        hit = False
        for idx in passed:
            doc, page, _ = chunks[idx]
            if exp['doc'] in doc and abs(page - exp['page']) <= PAGE_TOLERANCE:
                hit = True
                break
        mark = '✓' if hit else '✗'
        detail = f"  [{mark}] {c['question']}  期望:{exp['doc']}第{exp['page']}页"
        if p['hit_rank']:
            detail += f"  命中排名:{p['hit_rank']}  best={p['best_score']:.4f}"
        else:
            top1_doc, top1_page, _ = chunks[p['order'][0]]
            detail += f"  未命中! 实际top1:{top1_doc}第{top1_page}页({p['best_score']:.4f})"
        print(detail)

    # 阈值扫描
    print(f'\n{"阈值":>6} {"命中率":>8} {"MRR":>7} {"误伤拒答":>10} {"无答案正确拒答":>14}')
    best = None
    for t in THRESHOLDS:
        answerable = [p for p in per_q if not p['case'].get('no_answer')]
        noans = [p for p in per_q if p['case'].get('no_answer')]

        hits, ranks = 0, []
        rejected = 0
        for p in answerable:
            passed = [idx for idx in p['order'] if p['sims'][idx] >= t][:3]
            if not passed:
                rejected += 1
                continue
            # 判断 top-3 是否命中
            ok = False
            for idx in passed:
                doc, page, _ = chunks[idx]
                exp = p['case']['expect']
                if exp['doc'] in doc and abs(page - exp['page']) <= PAGE_TOLERANCE:
                    ok = True
                    break
            if ok:
                hits += 1
                ranks.append(1.0 / min(passed.index(next(
                    idx for idx in passed
                    if p['case']['expect']['doc'] in chunks[idx][0]
                    and abs(chunks[idx][1] - p['case']['expect']['page']) <= PAGE_TOLERANCE)) + 1, 3))
        correct_refuse = sum(1 for p in noans if p['best_score'] < t)
        hit_rate = hits / len(answerable)
        mrr = sum(ranks) / len(answerable) if ranks else 0.0
        print(f'{t:>6} {hit_rate:>7.0%} {mrr:>7.2f} {rejected:>10} {correct_refuse:>14}')

        # 推荐规则：误伤=0 且命中率最高的最低阈值
        if rejected == 0 and (best is None or hit_rate > best[1] or
                              (hit_rate == best[1] and mrr > best[2])):
            best = (t, hit_rate, mrr)

    print(f'\n推荐阈值：{best[0]}（命中率 {best[1]:.0%}，MRR {best[2]:.2f}，零误伤）')
    print('当前 config.SIM_THRESHOLD =', __import__('config').SIM_THRESHOLD)

    # 无答案题的 best_score 参考（判断拒答闸门的天然分界）
    print('\n无答案题的最高相似度（越低说明阈值闸门越好挡）：')
    for p in per_q:
        if p['case'].get('no_answer'):
            print(f"  {p['case']['question']}  best={p['best_score']:.4f}")


if __name__ == '__main__':
    main()
