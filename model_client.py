# -*- coding: utf-8 -*-
"""
模型调用层
职责：封装与 OpenAI 兼容接口的全部 HTTP 细节，向上层只暴露一个纯 Python 函数。
路由层和 RAG 层不需要知道 requests、URL、Bearer 这些概念；
将来换模型服务商（如本地 Ollama），只改这个文件，其他代码零改动。
"""
import requests

import config


def _auth_headers():
    """公共请求头。两个调用函数共用，避免复制粘贴两份（改 Key 逻辑时只改一处）"""
    return {
        'Content-Type': 'application/json',
        # Key 只出现在服务端发往模型服务的请求头里，绝不会出现在给浏览器的响应里
        'Authorization': f'Bearer {config.API_KEY}',
    }


def call_model(messages, temperature=0.3):
    """调用对话模型，返回模型回复的纯文本。

    参数
    ----
    messages : 消息列表，每项 {'role': 'system'|'user'|'assistant', 'content': str}
               这是 OpenAI 兼容接口的标准对话格式，多轮历史就是往这个列表里追加
    temperature : 采样温度。0 越接近"永远选概率最高的词"（稳定、保守），
                  1 越随机（有创意、易跑偏）。答疑场景要稳，取 0.3

    失败行为
    --------
    抛出异常，不在本层吞掉——由调用方（路由层）决定怎么向用户呈现。
    这是分层原则：本层只负责"忠实翻译 HTTP 结果"。
    """
    headers = _auth_headers()
    payload = {
        'model': config.MODEL_NAME,       # 用哪个模型，来自 config
        'messages': messages,             # 完整对话（system + 历史 + 本轮）
        'temperature': temperature,
        'stream': False,                  # False=一次性返回全文；True=逐字流式（体验更炫，阶段6有余力再加）
    }

    # timeout=60：模型生成一条长回复可能要 10~30 秒。
    # 不设 timeout 是大忌——requests 默认永远等待，服务会被卡死的请求拖垮
    resp = requests.post(config.CHAT_URL, headers=headers, json=payload, timeout=60)

    # 状态码 4xx/5xx 时抛异常。不在这一层解析错误体、不 return 错误字符串——
    # "出错了"必须以异常的形式向上传递，否则上层无法区分"成功回复"和"错误文案"
    resp.raise_for_status()

    # OpenAI 兼容格式的回复结构：
    # data['choices'][0]['message']['content'] —— 记住这条路径，所有兼容接口都长这样
    data = resp.json()
    return data['choices'][0]['message']['content']


def call_vision_ocr(image_b64, prompt='转录图片中的全部文字'):
    """调用 OCR 视觉模型，把一张图片转录成纯文本。

    与 call_model 的唯一结构差异：content 不再是纯字符串，
    而是分段列表（image_url 段 + text 段）——这是多模态接口的固定格式。
    """
    payload = {
        'model': config.OCR_MODEL,
        'messages': [{'role': 'user', 'content': [
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + image_b64}},
            {'type': 'text', 'text': prompt},
        ]}],
        'temperature': 0.1,   # 转录任务零容错：一个字都不能改，温度必须压到底
    }
    resp = requests.post(config.CHAT_URL, headers=_auth_headers(), json=payload, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    return data['choices'][0]['message']['content']


def embed_batch(texts):
    """向量化一批文本（≤10条，DashScope 单批上限），返回向量列表。

    接口同样是 OpenAI 兼容格式，注意两点：
    1. input 是字符串列表（批量），返回 data 数组与输入一一对应
    2. 按 item['index'] 排序后再取 embedding，保证顺序与输入严格一致
    """
    payload = {'model': config.EMBED_MODEL, 'input': texts, 'encoding_format': 'float'}
    resp = requests.post(config.EMBED_URL, headers=_auth_headers(), json=payload, timeout=60)
    resp.raise_for_status()
    data = resp.json()['data']
    return [item['embedding'] for item in sorted(data, key=lambda x: x['index'])]
