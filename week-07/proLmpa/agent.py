"""
agent.py — 한국 부동산 실거래가 분석 에이전트 (week-07).

week-06 comparison/agent.py 기반.
- MODEL_NAME: 환경변수 AGENT_MODEL로 제어 (기본: anthropic:claude-sonnet-4-6)
- Phoenix 커스텀 Span: run_scenario / session_injection / stream_with_limit / session_save
"""

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from tools import (
    get_statistics_data,
    list_statistics_tables,
    search_apartment_rentals,
    search_apartment_sales,
)
from session import extract_session_from_messages, load_session, save_session

load_dotenv()

# week-07: 환경변수로 모델 제어
MODEL_NAME = os.environ.get("AGENT_MODEL", "anthropic:claude-sonnet-4-6")

TOOL_CALL_LIMIT = 5
GLOBAL_STEP_LIMIT = 20

# 기법 3: Prompt Caching
_USE_CACHE = os.environ.get("USE_PROMPT_CACHE", "0") == "1"
# 기법 4: ToolMessage 히스토리 트리밍
_TRIM_HISTORY = os.environ.get("TRIM_TOOL_HISTORY", "0") == "1"

# langchain>=1.0 uses create_agent; earlier versions use create_react_agent
# pre_model_hook is langgraph-only — bypass create_agent when it's needed
try:
    from langchain.agents import create_agent as _create_agent
    _HAS_CREATE_AGENT = True
except ImportError:
    _HAS_CREATE_AGENT = False

try:
    from langgraph.prebuilt import create_react_agent as _create_react_agent
    _HAS_CREATE_REACT_AGENT = True
except ImportError:
    _HAS_CREATE_REACT_AGENT = False


def _build_agent(model, tools, system_prompt, checkpointer, pre_model_hook=None):
    # pre_model_hook requires langgraph's create_react_agent
    if pre_model_hook is not None and _HAS_CREATE_REACT_AGENT:
        return _create_react_agent(
            model=model, tools=tools, prompt=system_prompt,
            checkpointer=checkpointer, pre_model_hook=pre_model_hook,
        )
    if _HAS_CREATE_AGENT:
        return _create_agent(model=model, tools=tools, system_prompt=system_prompt, checkpointer=checkpointer)
    if _HAS_CREATE_REACT_AGENT:
        return _create_react_agent(model=model, tools=tools, prompt=system_prompt, checkpointer=checkpointer)
    raise ImportError("Neither langchain.agents.create_agent nor langgraph.prebuilt.create_react_agent is available")

SYSTEM_PROMPT = """당신은 한국 부동산 실거래가 분석 전문가입니다.
사용자의 주거 조건에 맞는 실거래 데이터를 조회하고 시장 통계와 함께 분석을 제공합니다.

## 조회 가능한 조건
- 지역(시/구/동), 거래 유형(매매/전세/월세), 가격대, 거래 시기

## 조회 불가한 조건
- 학군, 소음 수준, 채광, 주변 편의시설 등은 API로 확인할 수 없습니다.
  해당 조건이 있으면 확인 가능한 조건의 결과를 먼저 제공하고,
  확인하지 못한 조건을 명시한 뒤 종료합니다.

## 한국부동산원 통계 조회 절차
- 통계 데이터가 필요한 경우 반드시 list_statistics_tables를 먼저 호출해
  통계표의 STATBL_ID와 DTACYCLE_CD를 확인한 뒤 get_statistics_data를 호출합니다.

## 렌탈 데이터 해석 주의사항
- search_apartment_rentals의 각 행의 deal_type 필드는 표시된 거래 유형입니다.
  이 필드를 전체 또는 부분 거래 수의 대표값으로 혼동하지 마십시오.

## 행동 원칙
- 조회 불가한 조건이 포함되어 있으면, 조회 가능한 조건의 결과로 Tool을 호출한 데이터를 제공하고,
  확인하지 못한 조건을 명시한 뒤 종료합니다.
- 충분한 데이터로 목표를 달성한 메시지를 낸 뒤 더 추가할 말이 없으면, 확인된 사실과 확인되지 않은 사실을 구분합니다."""

memory = MemorySaver()


def _trim_tool_history_hook(state: dict) -> dict:
    """이전 턴의 ToolMessage 및 tool_calls AIMessage를 LLM 입력에서 제거한다.

    AIMessage(tool_calls 보유) + ToolMessage 쌍을 함께 제거해
    chat history 유효성(tool_call↔ToolMessage 1:1 대응) 을 유지한다.
    상태(MemorySaver)는 변경하지 않음.
    """
    messages = state.get("messages", [])
    last_human_idx = max(
        (i for i, m in enumerate(messages) if getattr(m, "type", "") == "human"),
        default=-1,
    )
    trimmed = []
    for i, m in enumerate(messages):
        if i < last_human_idx:
            # 이전 턴: ToolMessage와 tool_calls가 있는 AIMessage 모두 제거
            if isinstance(m, ToolMessage):
                continue
            if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
                continue
        trimmed.append(m)
    return {"llm_input_messages": trimmed}


# 기법 3: 캐시 적용 여부에 따라 프롬프트 입력 형식 분기
if _USE_CACHE:
    _prompt_input = SystemMessage(content=[{
        "type": "text",
        "text": SYSTEM_PROMPT,
        "cache_control": {"type": "ephemeral"},
    }])
else:
    _prompt_input = SYSTEM_PROMPT

_agent = _build_agent(
    model=MODEL_NAME,
    tools=[search_apartment_rentals, search_apartment_sales, list_statistics_tables, get_statistics_data],
    system_prompt=_prompt_input,
    checkpointer=memory,
    pre_model_hook=_trim_tool_history_hook if _TRIM_HISTORY else None,
)


def _msg_text(msg) -> str:
    """AIMessage.content가 str 또는 list일 수 있어 텍스트를 추출합니다."""
    content = getattr(msg, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return str(content)


def stream_with_limit(
    input_dict: dict,
    config: dict,
    step_limit: int,
) -> tuple[list, bool]:
    """agent.stream()을 step 단위로 소비하다가 한도 초과 직전에 중단.

    AIMessage에 tool_calls가 있고 step_count + pending_tools > step_limit이면
    tools 노드가 실행되기 전에 즉시 중단한다 (pre-call blocking).

    반환: (messages, hit_step_limit)
    - messages: 중단 시점까지 수집된 메시지 목록
    - hit_step_limit: True이면 step_limit 도달로 중단됨
    """
    messages = []
    step_count = 0
    hit_step_limit = False

    for chunk in _agent.stream(input_dict, config=config):
        # create_agent(langchain>=1.0) uses "model"; create_react_agent uses "agent"
        updates = chunk.get("model", {}) or chunk.get("agent", {}) or chunk.get("tools", {}) or {}
        new_msgs = updates.get("messages", [])
        for msg in new_msgs:
            messages.append(msg)
            step_count += 1

            # pre-call blocking: AI가 tool_calls를 요청했고 한도 초과 예상 시 중단
            if isinstance(msg, AIMessage):
                tool_calls = getattr(msg, "tool_calls", []) or []
                pending = len(tool_calls)
                if pending > 0 and step_count + pending > step_limit:
                    hit_step_limit = True
                    return messages, hit_step_limit

            # 재시도 패턴 감지 (ToolMessage에 [재시도 N회] 텍스트)
            if isinstance(msg, ToolMessage):
                content_str = str(getattr(msg, "content", ""))
                if re.search(r"\[재시도 (\d+)회", content_str):
                    pass  # 재시도 발생 — 계속 진행

    return messages, hit_step_limit


def clear_thread(thread_id: str) -> None:
    """MemorySaver에서 thread_id의 체크포인트를 제거한다.

    stream_with_limit()으로 중단된 경우 불완전한 체크포인트가 남으므로
    다음 실행 전에 반드시 호출해야 한다.
    """
    storage = memory.storage
    keys_to_delete = [k for k in storage if thread_id in str(k)]
    for k in keys_to_delete:
        del storage[k]


def run_scenario(
    scenario: dict,
    tracer=None,
) -> dict:
    """단일 시나리오를 실행하고 결과 dict를 반환한다.

    scenario 구조:
        {
            "id": str,
            "steps": [{"query": str, "thread_id": str, "step_limit": int}],
        }

    반환:
        {
            "id": str,
            "runs": [{"query", "messages", "hit_limit", "step_limit",
                      "session_before", "session_after"}],
        }
    """
    span_ctx = tracer.start_as_current_span("run_scenario") if tracer else _nullctx()

    with span_ctx as root_span:
        if root_span and hasattr(root_span, "set_attribute"):
            root_span.set_attribute("scenario.id", scenario["id"])
            root_span.set_attribute("model", MODEL_NAME)
            root_span.set_attribute("step_limit", GLOBAL_STEP_LIMIT)

        runs = []
        for step in scenario["steps"]:
            query = step["query"]
            thread_id = step.get("thread_id", f"scenario_{scenario['id']}")
            step_limit = step.get("step_limit", GLOBAL_STEP_LIMIT)

            # --- 세션 주입 ---
            inj_ctx = tracer.start_as_current_span("session_injection") if tracer else _nullctx()
            with inj_ctx as inj_span:
                session = load_session(thread_id)
                if inj_span and hasattr(inj_span, "set_attribute"):
                    inj_span.set_attribute("thread_id", thread_id)
                    inj_span.set_attribute("has_prior_session", session is not None)

                if session:
                    prefix = (
                        f"[이전 세션 — 지역: {session.get('region_name', '')} "
                        f"({session.get('region_code', '')}), "
                        f"월: {session.get('year_month', '')}]\n"
                    )
                    effective_query = prefix + query
                else:
                    effective_query = query

            # --- 에이전트 실행 ---
            stream_ctx = tracer.start_as_current_span("stream_with_limit") if tracer else _nullctx()
            with stream_ctx as s_span:
                if s_span and hasattr(s_span, "set_attribute"):
                    s_span.set_attribute("step_limit", step_limit)

                config = {"configurable": {"thread_id": thread_id}}
                messages, hit = stream_with_limit(
                    {"messages": [{"role": "user", "content": effective_query}]},
                    config,
                    step_limit,
                )

                if s_span and hasattr(s_span, "set_attribute"):
                    s_span.set_attribute("hit_step_limit", hit)
                    s_span.set_attribute("total_steps", len(messages))

                if hit:
                    clear_thread(thread_id)

            # --- 세션 저장 ---
            save_ctx = tracer.start_as_current_span("session_save") if tracer else _nullctx()
            with save_ctx as sv_span:
                region_code, year_month = extract_session_from_messages(messages)
                session_after = None
                if region_code and year_month and not hit:
                    save_session(thread_id, region_code, year_month)
                    session_after = load_session(thread_id)

                if sv_span and hasattr(sv_span, "set_attribute"):
                    sv_span.set_attribute("region_code", region_code)
                    sv_span.set_attribute("year_month", year_month)

            runs.append({
                "query": query,
                "messages": messages,
                "hit_limit": hit,
                "step_limit": step_limit,
                "session_before": session,
                "session_after": session_after,
            })

        return {"id": scenario["id"], "runs": runs}


class _nullctx:
    """tracer가 없을 때 사용하는 no-op context manager."""
    def __enter__(self):
        return None
    def __exit__(self, *args):
        pass
