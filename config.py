# -*- coding: utf-8 -*-
"""
全局配置文件
职责：整个项目所有"可能变化的参数"都集中在这里，其他文件只从这里导入。
好处：
  1. 换模型/调切块参数只改这一个文件
  2. API Key 只在一个地方读取，且只允许从环境变量读
"""
import os

# ---------- API Key（服务端环境变量，界面与代码中不得出现明文） ----------
API_KEY = os.getenv("DASHSCOPE_API_KEY")
if not API_KEY:
    # import 时立即报错（fail fast）：启动的瞬间就知道配置缺失，
    # 而不是等到第一次调用 API 才在某个请求里失败
    raise RuntimeError("未设置环境变量 DASHSCOPE_API_KEY，请先 setx 后重启终端")

# ---------- 模型服务（阿里云百炼，OpenAI 兼容接口） ----------
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
CHAT_URL = BASE_URL + "/chat/completions"   # 对话接口
EMBED_URL = BASE_URL + "/embeddings"        # 向量化接口
MODEL_NAME = "qwen-plus"                    # 对话模型
EMBED_MODEL = "text-embedding-v3"           # 向量模型
OCR_MODEL = "qwen-vl-ocr"                   # OCR 转录模型（知识库预处理用）
OCR_SCALE = 2.0                             # PDF 渲染倍率：约 1200px 宽，OCR 够用且省 token

# ---------- RAG 检索参数（阶段3 会逐个用到） ----------
CHUNK_SIZE = 300       # 每块字符数：太小→语义被切断；太大→一块里混多个主题
CHUNK_OVERLAP = 50     # 相邻块重叠字符数：防止关键句恰好被切在边界上
TOP_K = 3              # 每次提问检索出最相关的几块
SIM_THRESHOLD = 0.3    # 相似度阈值：低于它的块不参与回答（防幻觉第一道闸）
