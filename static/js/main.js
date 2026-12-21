// 前端唯一职责：收集输入 → POST /api/ask → 渲染回复；切换视图；加载历史记录
// 不做任何业务处理，AI 能力全部在后端（三层架构中的"前端层"边界）

const chatBox = document.getElementById('chat-box');
const form = document.getElementById('ask-form');
const input = document.getElementById('question-input');
const sendBtn = document.getElementById('send-btn');
const newChatBtn = document.getElementById('new-chat-btn');
const recordsList = document.getElementById('records-list');

const WELCOME = '<div class="msg msg-ai">你好！我是基于课程知识库的答疑助手，请提问。</div>';

// 会话 id 由后端生成，前端只负责保存（localStorage 刷新不丢）和回传
let conversationId = localStorage.getItem('conversation_id') || '';

// ---------- 消息渲染 ----------
function addMessage(text, role) {
    const div = document.createElement('div');
    div.className = 'msg ' + (role === 'user' ? 'msg-user' : 'msg-ai');
    div.textContent = text;  // 用 textContent 而非 innerHTML：用户输入按纯文本渲染，天然防 XSS 注入
    chatBox.appendChild(div);
    chatBox.scrollTop = chatBox.scrollHeight;
    return div;  // 返回节点引用，便于后续追加样式（如拒答标记）
}

// 前端错误分级三档（阶段6）：不同错误类型 → 不同文案与样式
// 注意：文案只描述现象与建议，不含异常堆栈/内部路径（防信息泄漏）
function addError(kind, detail) {
    const config = {
        // 网络异常：请求根本没到服务器（fetch 抛异常）
        net:    { cls: 'msg-err-net',    text: '⚠ 网络异常，无法连接服务器，请确认服务已启动' },
        // 参数错误：服务端 4xx，用户输入的问题
        param:  { cls: 'msg-err-param',  text: '提交未通过：' + detail },
        // 服务端错误：5xx，建议重试
        server: { cls: 'msg-err-server', text: '⚠ 服务暂时不可用（' + detail + '），请稍后重试' },
    }[kind];
    const div = addMessage(config.text, 'ai');
    div.classList.add(config.cls);
}

// ---------- 提问 ----------
form.addEventListener('submit', async (e) => {
    e.preventDefault();  // 阻止表单默认行为（整页刷新）
    const question = input.value.trim();
    if (!question) {
        addMessage('请输入问题后再发送', 'ai');  // 静默返回是坏体验，明确告知用户
        input.focus();
        return;
    }

    addMessage(question, 'user');
    input.value = '';
    sendBtn.disabled = true;          // 请求期间禁用按钮，防重复提交
    sendBtn.textContent = '思考中…';

    try {
        const resp = await fetch('/api/ask', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ question, conversation_id: conversationId })
        });
        const data = await resp.json();
        // 无论成功失败，响应里带回了 conversation_id 就更新（错误也不中断会话）
        if (data.conversation_id) {
            conversationId = data.conversation_id;
            localStorage.setItem('conversation_id', conversationId);
        }

        if (resp.ok) {
            const aiDiv = addMessage(data.answer, 'ai');
            // refused=true：模型声明资料不足以回答，用区别样式提示（结构化输出被程序消费）
            if (data.refused) aiDiv.classList.add('msg-refused');
            // 来源引用由后端检索计算（非模型生成），页码不可能被编造
            if (data.sources && data.sources.length) {
                const s = document.createElement('div');
                s.className = 'msg-sources';
                s.textContent = '📚 来源: ' + data.sources
                    .map(x => `${x.doc} 第${x.page}页 (相似度${x.score})`).join(' · ');
                chatBox.appendChild(s);
            }
        } else if (resp.status < 500) {
            addError('param', data.message || ('请求被拒绝(' + resp.status + ')'));
        } else {
            addError('server', resp.status);
        }
    } catch (err) {
        // 走到这里说明请求根本没到服务器（断网/服务未启动）
        addError('net');
    } finally {
        sendBtn.disabled = false;
        sendBtn.textContent = '发送';
        input.focus();
    }
});

// ---------- 新对话：清空 cid 与聊天窗口，旧记录保留在记录页 ----------
newChatBtn.addEventListener('click', () => {
    conversationId = '';
    localStorage.removeItem('conversation_id');
    chatBox.innerHTML = WELCOME;
    input.focus();
});

// ---------- Tab 切换 ----------
document.querySelectorAll('.tab').forEach(tab => {
    tab.addEventListener('click', () => {
        document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
        tab.classList.add('active');
        document.querySelectorAll('.view').forEach(v => v.classList.add('hidden'));
        document.getElementById('view-' + tab.dataset.view).classList.remove('hidden');
        if (tab.dataset.view === 'records') loadRecords();
    });
});

// ---------- 历史记录加载与渲染 ----------
async function loadRecords() {
    try {
        const resp = await fetch('/api/records?limit=10');
        if (!resp.ok) throw new Error(resp.status);
        const data = await resp.json();
        renderRecords(data.records);
    } catch (err) {
        recordsList.innerHTML = '<p class="records-tip">记录加载失败，请确认服务已启动后重试</p>';
    }
}

function renderRecords(records) {
    if (!records.length) {
        recordsList.innerHTML = '<p class="records-tip">还没有历史记录，去提问吧！</p>';
        return;
    }
    recordsList.innerHTML = '';  // 逐个用 DOM API 构建（textContent 防注入）
    records.forEach(session => {
        const card = document.createElement('div');
        card.className = 'session-card';

        const head = document.createElement('div');
        head.className = 'session-head';
        head.textContent = `会话 ${session.conversation_id} · ${session.created_at}`;
        card.appendChild(head);

        session.messages.forEach(m => {
            const div = document.createElement('div');
            div.className = 'rec-msg ' + (m.role === 'user' ? 'rec-user' : 'rec-ai');
            div.textContent = (m.role === 'user' ? '问：' : '答：') + m.content;
            card.appendChild(div);
            // 拒答轮次琥珀标记（数据来自 messages.refused 字段，非内容猜测）
            if (m.role === 'assistant' && m.refused) div.classList.add('rec-refused');
        });

        recordsList.appendChild(card);
    });
}
