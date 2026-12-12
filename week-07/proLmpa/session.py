"""
session.py — 세션 메타데이터 영속화 (thread_id별 마지막 조회 지역·월 저장).

session_store.json 파일에 thread_id를 키로 {region_code, year_month} 저장.
"""

import json
import os
from pathlib import Path

_SESSION_FILE = Path(__file__).parent / "session_store.json"

REGION_NAMES = {
    "11110": "종로구",
    "11140": "중구",
    "11170": "용산구",
    "11200": "성동구",
    "11215": "광진구",
    "11230": "동대문구",
    "11260": "중랑구",
    "11290": "성북구",
    "11305": "강북구",
    "11320": "도봉구",
    "11350": "노원구",
    "11380": "은평구",
    "11410": "서대문구",
    "11440": "마포구",
    "11470": "양천구",
    "11500": "강서구",
    "11530": "구로구",
    "11545": "금천구",
    "11560": "영등포구",
    "11590": "동작구",
    "11620": "관악구",
    "11650": "서초구",
    "11680": "강남구",
    "11710": "송파구",
    "11740": "강동구",
}


def _load_store() -> dict:
    """세션 스토어 파일 전체를 읽어 dict로 반환. 파일 없으면 {}."""
    if not _SESSION_FILE.exists():
        return {}
    with open(_SESSION_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_store(store: dict) -> None:
    """세션 스토어 dict를 파일에 저장."""
    with open(_SESSION_FILE, "w", encoding="utf-8") as f:
        json.dump(store, f, ensure_ascii=False, indent=2)


def load_session(thread_id: str) -> dict | None:
    """thread_id에 해당하는 세션을 반환. 없으면 None.

    Returns:
        {"region_code": str, "region_name": str, "year_month": str} 또는 None
    """
    store = _load_store()
    return store.get(thread_id)


def save_session(thread_id: str, region_code: str, year_month: str) -> None:
    """thread_id에 대해 region_code와 year_month를 저장."""
    store = _load_store()
    region_name = REGION_NAMES.get(region_code, region_code)
    store[thread_id] = {
        "region_code": region_code,
        "region_name": region_name,
        "year_month": year_month,
    }
    _save_store(store)


def extract_session_from_messages(messages: list) -> tuple[str, str]:
    """AIMessage.tool_calls에서 첫 번째 search_* 호출의 region_code, year_month 추출.

    Returns:
        (region_code, year_month) — 찾지 못하면 ("", "")
    """
    from langchain_core.messages import AIMessage

    for msg in messages:
        if not isinstance(msg, AIMessage):
            continue
        tool_calls = getattr(msg, "tool_calls", []) or []
        for tc in tool_calls:
            name = tc.get("name", "")
            if name.startswith("search_"):
                args = tc.get("args", {})
                region_code = args.get("region_code", "")
                year_month = args.get("year_month", "")
                if region_code and year_month:
                    return region_code, year_month
    return "", ""
