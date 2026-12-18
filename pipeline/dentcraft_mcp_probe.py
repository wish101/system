# -*- coding: utf-8 -*-
"""DentCraft MCP stdio 客户端探针: 启动 server, 握手, 列工具。"""
import json
import subprocess
import sys
import threading

EXE = r"E:\数据\模型\DentCraft\dentcraft-cli.exe"
proc = subprocess.Popen([EXE, "mcp"], stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        text=True, encoding="utf-8", bufsize=1)

responses = {}

def reader():
    for line in proc.stdout:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception:
            print("[stderr-like]", line[:120])
            continue
        if "id" in msg:
            responses[msg["id"]] = msg
            print(f"<<< id={msg['id']} 响应到达")

t = threading.Thread(target=reader, daemon=True)
t.start()

def send(payload, wait_id, timeout=60):
    proc.stdin.write(json.dumps(payload) + "\n")
    proc.stdin.flush()
    import time
    t0 = time.time()
    while wait_id not in responses and time.time() - t0 < timeout:
        time.sleep(0.2)
    return responses.get(wait_id)

# 1. initialize
r = send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
    "protocolVersion": "2024-11-05",
    "capabilities": {},
    "clientInfo": {"name": "crown-pipeline", "version": "0.1"}}}, 1)
if r:
    info = r.get("result", {})
    print("server:", info.get("serverInfo", {}))
    print("capabilities:", json.dumps(info.get("capabilities", {}))[:200])
else:
    print("initialize 超时"); sys.exit(1)

# 2. initialized 通知(无 id)
proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
proc.stdin.flush()

# 3. tools/list
r = send({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}, 2)
if r:
    tools = r.get("result", {}).get("tools", [])
    print(f"\n工具数: {len(tools)}")
    for t_ in tools:
        print(f" - {t_['name']}: {t_.get('description','')[:60]}")
else:
    print("tools/list 超时")

proc.terminate()
