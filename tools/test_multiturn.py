# -*- coding: utf-8 -*-
"""多轮对话功能测试脚本（报告第五章 功能测试记录 用）

前提：先启动 python app.py，再运行本脚本
    python tools/test_multiturn.py

测试项：
    T1 不带 conversation_id 首问 → 响应应含新 conversation_id
    T2 携带 cid 追问指代句 → 回答应体现对首问上下文的理解
    T3 错误响应带回 conversation_id → 空问题请求带 cid，错误体也应含 cid
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import requests   # noqa: E402

BASE = 'http://127.0.0.1:5000/api/ask'


def main():
    print('===== T1 首问（不带 conversation_id）=====')
    r1 = requests.post(BASE, json={'question': '三次握手是干什么的？'}, timeout=90).json()
    print('回答:', r1['answer'][:100])
    cid = r1.get('conversation_id', '')
    print('conversation_id:', cid, '→', 'PASS' if cid else 'FAIL')

    print('\n===== T2 追问指代句（携带 cid）=====')
    r2 = requests.post(BASE, json={'question': '那它的第二次握手具体交换了什么？',
                                   'conversation_id': cid}, timeout=90).json()
    print('回答:', r2['answer'][:150])
    ok2 = r2.get('conversation_id') == cid and '资料中' not in r2['answer']
    print('cid 一致:', r2.get('conversation_id') == cid, '→', 'PASS' if ok2 else 'FAIL')

    print('\n===== T3 错误响应是否带回 cid =====')
    r3 = requests.post(BASE, json={'question': '', 'conversation_id': cid}, timeout=30).json()
    print('错误体:', r3)
    print('cid 带回:', r3.get('conversation_id') == cid, '→', 'PASS' if r3.get('conversation_id') == cid else 'FAIL')

    print('\n总结: 请人工确认 T2 回答是否正确解析了"它"的指代（讲到 SYN/ACK 即为理解）')


if __name__ == '__main__':
    main()
