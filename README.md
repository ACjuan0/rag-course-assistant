# 课程答疑助手

基于 RAG 的垂直领域课程问答系统：以《计算机网络》课程 PPT（图片型 PDF）为知识库，支持多轮对话、来源页码引用、双闸拒答与结构化输出。

## 功能一览

| 功能 | 说明 |
|------|------|
| 💬 知识库问答 | OCR 转录 → 按页切块 → 向量检索 → 检索增强生成，回答附 📚 来源页码 |
| 🔄 多轮对话 | 后端从 SQLite 组装最近 3 轮历史，追问可解析指代（"那它的第二次握手…"） |
| 📚 历史记录 | 按会话查看成对问答记录，拒答轮次琥珀标记 |
| 🛡 双闸拒答 | 相似度阈值挡"彻底无关" + 模型自拒（refused 字段）挡"沾边但不相关" |
| 🧪 检索评测 | 14 题标注评测集，阈值扫描报告 Hit@3 / MRR / 误伤率 |

## 启动步骤

```powershell
# 0. 配置 API Key（阿里云百炼，服务端环境变量，代码与界面不出现明文）
setx DASHSCOPE_API_KEY "sk-你的Key"    # 设置后需重启终端/IDE

# 1. 安装依赖
pip install -r requirements.txt

# 2.（一次性）知识库 OCR 预处理：图片型 PDF → 文本缓存
#    项目已附带 data/text_cache/ 成品缓存，此步可跳过；换新 PDF 时才需重跑
python tools/ocr_knowledge.py

# 3.（一次性）构建向量索引：切块 + 嵌入 + 写入 data/vectors.db
#    项目已附带 data/vectors.db 成品索引，此步可跳过
python tools/build_index.py

# 4. 启动
python app.py
# 浏览器打开 http://127.0.0.1:5000
```

复跑检索评测（约消耗 14 次嵌入调用）：

```powershell
python tools/eval_retrieval.py
```

## 目录结构

```
课程答疑助手demo/
├── app.py                # Flask 主入口：路由 /api/ask /api/records，会话管理，JSON 解析容错
├── config.py             # 全局配置：环境变量 Key、模型名、RAG 参数（fail-fast 检查）
├── model_client.py       # 模型调用层：对话 / 嵌入 / OCR 三个接口的统一封装
├── rag/__init__.py       # 检索层：按页解析 → 切块 → 嵌入 → SQLite 向量缓存 → 余弦 Top-K
├── tools/
│   ├── ocr_knowledge.py  # 一次性：图片型 PDF 的 OCR 预处理管线（断点续跑/并发/重试）
│   ├── build_index.py    # 一次性：构建向量索引
│   ├── eval_retrieval.py # 评测：阈值扫描 + 逐题明细
│   └── test_multiturn.py # 多轮对话自动测试（T1-T3）
├── templates/index.html  # 页面：问答 / 记录 双 Tab
├── static/               # 样式与前端逻辑（错误分级三档提示）
├── data/
│   ├── text_cache/       # OCR 文本缓存（27 个 .txt，38 万字符）
│   ├── vectors.db        # 向量索引（1857 块 × 1024 维）
│   ├── qa.db             # 会话与消息表
│   └── eval_set.json     # 检索评测集
└── requirements.txt
```

## 关键设计

- **按页切块**：PPT 一页天然一个主题，块自带"文档名+页码"元数据；引用来源由后端检索计算而非模型生成，页码不可能被编造
- **嵌入缓存**：块向量存 SQLite（float32 BLOB），重启秒加载，不重算不重扣费
- **结构化输出**：模型只输出 `{"answer", "refused"}` JSON；`parse_model_json` 三级容错（剥围栏→抓片段→降级兜底），解析失败服务不中断
- **历史防篡改**：对话历史由后端从数据库组装，前端只持 conversation_id；错误响应同样带回 cid

## 检索评测结论

14 题标注评测集（12 有答案 + 2 无答案）：**Hit@3 = 67%（页码严格口径）、MRR 0.54、误伤拒答 0**。阈值扫描显示命中率对阈值不敏感（排序决定命中）；无答案题与低分段相关题的相似度分布重叠，语义级无关必须依赖模型自拒兜底——双闸拒答设计经数据验证。

## 来源与改进点声明

- 参考开源项目 [RAG-Based-University-Assistant-Chatbot](https://github.com/SohaibBazaz/RAG-Based-University-Assistant-Chatbot)（15★）的 Prompt 设计模式："固定拒答短语作为程序化判断信号"——本项目将其演进为 refused 结构化字段
- 骨干代码来自本人课程实验改造：实验四 RAG 管线（切块/余弦检索/阈值过滤）、实验七 Flask 多模块骨架与错误处理、实验六会话持久化
- 改进点：图片型 PDF 的 OCR 预处理管线（原方案无法处理）、向量 SQLite 缓存、按页切块与引用溯源、多轮上下文、结构化输出与解析容错、检索评测体系
