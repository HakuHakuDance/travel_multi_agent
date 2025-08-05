#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
main.py
一个极简多智能体旅行规划 Demo
- Agent1 选“最佳旅行周”
- Agent2 推荐 5 个景点
- Agent3 汇总并输出
"""

from __future__ import annotations
import os
import sys
import json
import math
import datetime as dt
from typing import List, Dict, Tuple

import requests
import dashscope
from dateutil.relativedelta import relativedelta

# ───────────────────────────────
# 环境 & 常量
# ───────────────────────────────
API_KEY = os.getenv("DASHSCOPE_API_KEY")
if not API_KEY:
    sys.exit("请先 export DASHSCOPE_API_KEY=xxx")
dashscope.api_key = API_KEY
MODEL_NAME = "qwen-turbo"

# ───────────────────────────────
# Tool：通用 LLM 调用
# ───────────────────────────────
def chat_with_qwen(messages: List[Dict[str, str]]) -> str:
    """
    调用通义千问，返回 content 字符串
    messages: [{"role": "system"|"user", "content": "..."}]
    """
    try:
        resp = dashscope.Generation.call(
            model=MODEL_NAME,
            messages=messages,
            result_format="message"
        )
        return resp.output.choices[0].message.content.strip()
    except Exception as e:
        return f"【LLM 错误】{e}"

# ───────────────────────────────
# Agent-1：天气 + 最佳周选择
# ───────────────────────────────
def fetch_weather_weekly(lat: float, lon: float) -> List[Dict]:
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        "&daily=temperature_2m_max,temperature_2m_min,precipitation_sum,weathercode"
        "&timezone=auto"
        "&forecast_days=16"
    )
    r = requests.get(url, timeout=10)
    r.raise_for_status()  # 如果 4xx/5xx 立即抛异常，方便调试
    data = r.json()
    if "daily" not in data:
	    raise KeyError(f"Open-Meteo 返回异常：{data}")

    days = []
    daily = data["daily"]
    for i in range(len(daily["time"])):
	    days.append({
		    "date": daily["time"][i],
		    "max": daily["temperature_2m_max"][i],
		    "min": daily["temperature_2m_min"][i],
		    "rain": daily["precipitation_sum"][i],
		    "code": daily["weathercode"][i],
	    })
    return days

def pick_best_week(days: List[Dict]) -> Tuple[str, str]:
    """
    把 28 天按 7 天一组，计算每组“舒适度分数”
    分数 = 平均最高温在 20-28℃ 之间加分，降雨越少越好
    返回 (week_str, reason)
    """
    best_week, best_score = None, -math.inf
    for w in range(2):
        chunk = days[w*7 : (w+1)*7]
        if len(chunk) < 7:  # 边界保护
            continue
        avg_max = sum(d["max"] for d in chunk) / 7
        total_rain = sum(d["rain"] for d in chunk)
        # 简单评分公式
        score = 0
        if 20 <= avg_max <= 28:
            score += 20
        score -= total_rain
        if score > best_score:
            best_score = score
            start = dt.datetime.strptime(chunk[0]["date"], "%Y-%m-%d")
            best_week = f"{start.strftime('%m月%d日')} 开始的那一周"
    reason = f"该周平均最高温约 {avg_max:.1f}℃，总降雨量 {total_rain:.1f} mm，体感最舒适。"
    return best_week, reason

# ───────────────────────────────
# Agent-2：景点推荐
# ───────────────────────────────
def recommend_spots(city: str) -> List[Dict[str, str]]:
    """
    让 LLM 推荐 5 个景点+理由
    返回 [{"name": "故宫", "reason": "皇家气派"}, ...]
    """
    prompt = f"""
你是一位资深旅行达人。请为“{city}”推荐 5 个最值得去的景点。
输出格式必须是严格的 JSON 数组，每个对象包含 "name" 和 "reason"。
示例：
[
  {{"name": "故宫", "reason": "明清皇家宫殿，气势恢宏"}},
  ...
]
不要添加多余解释。
"""
    raw = chat_with_qwen([{"role": "user", "content": prompt}])
    try:
        return json.loads(raw)
    except Exception:
        return [{"name": "解析失败", "reason": raw}]

# ───────────────────────────────
# Agent-3：汇总输出
# ───────────────────────────────
def build_final_answer(city: str, week: str, week_reason: str, spots: List[Dict]) -> str:
    lines = [f"✈️ 目的地：{city}"]
    lines.append(f"📅 推荐出行周：{week}（{week_reason}）")
    lines.append("🌟 精选 5 大景点：")
    for idx, s in enumerate(spots, 1):
        lines.append(f"{idx}. {s['name']} —— {s['reason']}")
    return "\n".join(lines)

# ───────────────────────────────
# 城市→坐标 简易表，可扩展
# ───────────────────────────────
CITY_COORD = {
    "北京": (39.9042, 116.4074),
    "上海": (31.2304, 121.4737),
    "广州": (23.1291, 113.2644),
    "深圳": (22.5431, 114.0579),
    "成都": (30.5728, 104.0668),
    "西安": (34.3416, 108.9398),
    "杭州": (30.2741, 120.1551),
}

# ───────────────────────────────
# CLI 入口
# ───────────────────────────────
def main():
    city = input("请输入想去的城市：").strip()
    if city not in CITY_COORD:
        print("抱歉，暂无该城市坐标，请在 CITY_COORD 里补充。")
        return
    lat, lon = CITY_COORD[city]

    # Step-1 选周
    days = fetch_weather_weekly(lat, lon)
    week, week_reason = pick_best_week(days)

    # Step-2 景点
    spots = recommend_spots(city)

    # Step-3 汇总
    result = build_final_answer(city, week, week_reason, spots)
    print("\n" + "="*50)
    print(result)

if __name__ == "__main__":
    main()