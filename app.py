# -*- coding: utf-8 -*-
"""
Flask 主入口
职责：定义所有 HTTP 路由；每条路由只做"接收请求 → 调用处理函数 → 返回JSON"，
具体业务逻辑（模型调用、检索）都放在独立函数里，路由层保持薄。
"""
import json
import re
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

from flask import Flask, render_template, request, jsonify

import requests

import config  # 导入即触发 Key 检查（阶段0 的 fail fast）
import rag
from model_client import call_model

app = Flask(__name__)
# 关闭 JSON 中文转义：响应体直接显示中文，便于调试和报告截图
# （传输体积还会更小——中文 1 个 \uXXXX 占 6 字节，UTF-8 只要 3 字节）
app.json.ensure_ascii = False

# RAG 系统提示词（阶段5 升级：结构化输出）
# 关键变化：要求模型只输出 JSON 对象，用 refused 字段显式表达"资料不足以回答"
# ——让"模型想拒答"变成程序可读的信号，而不是藏在自然语言里
RAG_PROMPT = (
    '你是大学生课程答疑助手。请仅依据【参考资料】回答用户问题。\n'
    '输出要求：只输出一个 JSON 对象，格式为 {"answer": "你的回答", "refused": false}，'
    'JSON 之外不要输出任何文字。\n'
    'refused 规则：如果参考资料不足以回答问题，置为 true，此时 answer 写一句简短说明'
    '（如"参考资料中没有相关内容，建议换个问法或查阅教材对应章节"）；资料足够时置为 false。\n'
    '回答要简洁准确，不要编造资料之外的内容。'
)

# 启动时从 SQLite 加载知识索引（建库是一次性工作：python tools/build_index.py）
CHUNKS, EMB_MATRIX = rag.load_index()
if not CHUNKS:
    print('⚠ 知识索引为空：请先运行 python tools/build_index.py')

# ---------- 多轮对话存储（历史只由后端组装，前端禁止传入） ----------
QA_DB = Path(__file__).resolve().parent / 'data' / 'qa.db'
HISTORY_ROUNDS = 3   # 每次请求最多携带最近 3 轮历史，控制 token 成本


def init_qa_db():
    """建 sessions/messages 两张表（幂等）
    sessions:   id(=conversation_id) + 创建时间
    messages:   每轮问答的 user/assistant 两条记录，按插入序排列
    """
    conn = sqlite3.connect(QA_DB)
    conn.execute('CREATE TABLE IF NOT EXISTS sessions '
                 '(id TEXT PRIMARY KEY, created_at TEXT NOT NULL)')
    conn.execute('CREATE TABLE IF NOT EXISTS messages '
                 '(id INTEGER PRIMARY KEY AUTOINCREMENT, '
                 'conversation_id TEXT NOT NULL, role TEXT NOT NULL, '
                 'content TEXT NOT NULL, created_at TEXT NOT NULL)')
    # 阶段6 迁移：messages 补 refused 列（老库自动加列，已有数据不受影响）
    # 存 refused 而非靠内容文本猜拒答：模型拒答话术会变，字段才是可靠信号
    cols = [r[1] for r in conn.execute('PRAGMA table_info(messages)')]
    if cols and 'refused' not in cols:
        conn.execute('ALTER TABLE messages ADD COLUMN refused INTEGER NOT NULL DEFAULT 0')
    conn.commit()
    conn.close()


def new_session():
    """生成新会话（conversation_id 由后端生成，前端只负责保存和回传）"""
    cid = uuid.uuid4().hex[:12]
    conn = sqlite3.connect(QA_DB)
    conn.execute('INSERT INTO sessions (id, created_at) VALUES (?,?)',
                 (cid, datetime.now().isoformat(timespec='seconds')))
    conn.commit()
    conn.close()
    return cid


def get_history(conversation_id):
    """读取最近 3 轮历史 → [{'role','content'},...]（时间正序）

    DESC 取最新 LIMIT 6 条再 reverse：比先算偏移量简单且不易错
    """
    conn = sqlite3.connect(QA_DB)
    rows = conn.execute(
        'SELECT role, content FROM messages WHERE conversation_id=? '
        'ORDER BY id DESC LIMIT ?', (conversation_id, HISTORY_ROUNDS * 2)).fetchall()
    conn.close()
    return [{'role': r, 'content': c} for r, c in reversed(rows)]


def save_turn(conversation_id, question, answer, refused=False):
    """本轮 user + assistant 两条记录一起落库（原子成对）
    refused 落库：记录页的琥珀标记依赖这个字段，而不是猜内容
    """
    now = datetime.now().isoformat(timespec='seconds')
    conn = sqlite3.connect(QA_DB)
    conn.executemany(
        'INSERT INTO messages (conversation_id, role, content, created_at, refused) VALUES (?,?,?,?,?)',
        [(conversation_id, 'user', question, now, 0),
         (conversation_id, 'assistant', answer, now, int(refused))])
    conn.commit()
    conn.close()


def error_body(code, message, conversation_id=None):
    """统一错误体：只要请求带了 conversation_id 就原样带回，会话不因报错中断"""
    body = {'error': code, 'message': message}
    if conversation_id:
        body['conversation_id'] = conversation_id
    return body


def parse_model_json(text):
    """容错解析模型输出的结构化 JSON → (answer, refused, degraded)

    三级容错策略：
    1. 剥掉 ```json ... ``` 代码围栏（模型最爱犯的格式错误）
    2. 围栏没有就抓首个 { 到最后一个 } 之间的内容（应对 JSON 前后带杂话）
    3. 全都失败 → 降级兜底：原始回复当 answer、refused=false

    返回值 degraded 仅用于服务端日志，帮助区分"解析降级"与"API 调用失败"
    （后者是 502/504 响应，前者仍是正常 200 响应——两种故障可区分）
    """
    cleaned = text.strip()
    fenced = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', cleaned, re.S)
    if fenced:
        cleaned = fenced.group(1)
    else:
        start, end = cleaned.find('{'), cleaned.rfind('}')
        if start != -1 and end > start:
            cleaned = cleaned[start:end + 1]

    try:
        obj = json.loads(cleaned)
        answer = str(obj.get('answer') or '').strip()
        if answer:
            return answer, bool(obj.get('refused')), False
    except (json.JSONDecodeError, ValueError):
        pass

    print('⚠ JSON 解析失败，已降级为纯文本回答')
    return text.strip(), False, True


init_qa_db()   # 启动时建表


@app.route('/')  # GET（默认）：浏览器直接访问 http://127.0.0.1:5000 时命中
def index():
    """返回聊天页面。render_template 去 templates/ 目录找同名文件并渲染。"""
    return render_template('index.html')


@app.route('/api/ask', methods=['POST'])  # 只接受 POST，GET 访问会得到 405
def ask():
    """问答接口（阶段4 起支持多轮）。
    请求: {question, conversation_id?}  响应: {answer, sources, conversation_id}
    """
    # silent=True：请求体不是合法 JSON 时不抛异常，而是返回 None
    data = request.get_json(silent=True) or {}
    question = (data.get('question') or '').strip()
    cid = (data.get('conversation_id') or '').strip()

    if not question:
        # 参数错误 → 400；带了 cid 就带回（错误响应也要维持会话）
        return jsonify(error_body('empty_question', '问题不能为空', cid)), 400

    if not CHUNKS:
        # 知识库没建时直接明确报错（fail fast），不让模型裸答瞎编
        return jsonify(error_body('no_index', '知识库未建立，请先运行 python tools/build_index.py', cid)), 503

    # ① 会话管理：带了 cid 就沿用，没带就由后端新建
    if not cid:
        cid = new_session()

    # ② 检索：问题 → 向量 → 余弦 Top-K
    hits = rag.search(question, CHUNKS, EMB_MATRIX)
    if not hits:
        # 后端阈值拒答分支（拒答方式一）：检索无命中，连模型都不调
        # refused=true 与模型自拒（方式二）语义一致：未能依据资料回答
        answer = '资料中没有相关内容。'
        save_turn(cid, question, answer, refused=True)
        return jsonify({'answer': answer, 'refused': True, 'sources': [],
                        'conversation_id': cid})

    # ③ 组装参考资料：每块带"文档+页码"标记
    blocks, sources = [], []
    for rank, (idx, score) in enumerate(hits, 1):
        doc, page, text = CHUNKS[idx]
        blocks.append(f'【资料块{rank}｜{doc} 第{page}页】\n{text}')
        sources.append({'doc': doc, 'page': page, 'score': round(score, 4)})
    context = '\n\n'.join(blocks)

    # ④ 组装消息列表：system + 最近3轮历史 + 本轮提问
    # 历史从数据库读（后端组装），以 user/assistant 交替结构插入
    messages = (
        [{'role': 'system', 'content': RAG_PROMPT + '\n\n【参考资料】\n' + context}]
        + get_history(cid)
        + [{'role': 'user', 'content': question}]
    )
    try:
        # 结构化输出用低温 0.1：JSON 格式错误率随温度上升，转录/输出类任务必须压低
        raw = call_model(messages, temperature=0.1)
    except requests.exceptions.Timeout:
        return jsonify(error_body('timeout', '模型响应超时，请稍后重试', cid)), 504
    except requests.exceptions.RequestException:
        return jsonify(error_body('model_error', '模型服务暂时不可用，请稍后重试', cid)), 502

    # ⑤ 解析结构化输出（解析失败在函数内部降级兜底，不会抛异常）
    answer, refused, degraded = parse_model_json(raw)

    # ⑥ 落库必须在返回响应之前；refused=true 的轮次也是对话历史的一部分
    save_turn(cid, question, answer, refused)

    # sources 由后端检索结果计算，而非模型生成——引用页码不可能被模型编造
    return jsonify({'answer': answer, 'refused': refused, 'sources': sources,
                    'conversation_id': cid})


@app.route('/api/records', methods=['GET'])  # 只读接口，不修改任何数据
def records():
    """历史问答记录：sessions 列表 + 每会话的成对消息。
    ?limit=N 控制返回的会话数（默认10，上限50）
    """
    limit = max(1, min(request.args.get('limit', default=10, type=int), 50))
    conn = sqlite3.connect(QA_DB)
    sessions = conn.execute(
        'SELECT id, created_at FROM sessions ORDER BY created_at DESC LIMIT ?',
        (limit,)).fetchall()
    data = []
    for sid, created in sessions:
        msgs = conn.execute(
            'SELECT role, content, refused FROM messages WHERE conversation_id=? ORDER BY id',
            (sid,)).fetchall()
        data.append({
            'conversation_id': sid,
            'created_at': created,
            'messages': [{'role': r, 'content': c, 'refused': bool(f)}
                         for r, c, f in msgs],
        })
    conn.close()
    return jsonify({'records': data})


if __name__ == '__main__':
    # debug=True：代码改动后自动重启 + 出错时浏览器显示调试页（仅开发用）
    app.run(debug=True)
