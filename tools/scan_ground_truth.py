# -*- coding: utf-8 -*-
"""扫描知识库，为评测集定位真实标注（问题→期望文档+页码）"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import sqlite3

DB = Path(__file__).resolve().parent.parent / 'data' / 'vectors.db'
conn = sqlite3.connect(DB)

KEYWORDS = {
    '三次握手/建立连接': '握手',
    '子网掩码': '子网掩码',
    'UDP特点': 'UDP 是无连接',
    'TCP可靠传输': '可靠传输',
    'CSMA/CD 争用期': '争用期',
    'IP地址分类': 'A 类地址',
    'ARP 协议': 'ARP',
    '交换机工作原理': '交换机',
    '路由协议 RIP': 'RIP',
    'HTTP 报文': 'HTTP',
    'DNS 域名解析': '域名服务器',
    'VLAN': 'VLAN',
    'NAT': 'NAT',
    'DHCP': 'DHCP',
    '流量控制': '流量控制',
    '拥塞控制': '拥塞控制',
    'MAC 地址': 'MAC 地址',
    '奈氏准则/码元速率': '奈氏',
    '802.11 无线局域网': '802.11',
    '电路交换与分组交换': '分组交换',
}

for label, kw in KEYWORDS.items():
    rows = conn.execute(
        "SELECT doc, page, substr(text,1,50) FROM chunks WHERE text LIKE ? LIMIT 2",
        (f'%{kw}%',)).fetchall()
    print(f'--- {label} (含"{kw}") ---')
    for doc, page, t in rows:
        print(f'  {doc} 第{page}页 | {t}...')
conn.close()
