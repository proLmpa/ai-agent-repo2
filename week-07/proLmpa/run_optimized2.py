"""
run_optimized2.py — 추가 비용 최적화 4기법 적용 실행.

환경:
  AGENT_MODEL=anthropic:claude-haiku-4-5
  MAX_TOOL_ROWS=20
  USE_PROMPT_CACHE=1
  TRIM_FIELDS=1
  TRIM_TOOL_HISTORY=1

Phoenix 프로젝트: realestate-optimized2
출력: optimized2_log.md
"""

import os
import sys
import time
from datetime import datetime
from pathlib import Path

# 4기법 모두 활성화 (임포트 전에 설정)
os.environ["AGENT_MODEL"] = "anthropic:claude-haiku-4-5"
os.environ["MAX_TOOL_ROWS"] = "20"
os.environ["USE_PROMPT_CACHE"] = "1"
os.environ["TRIM_FIELDS"] = "1"
os.environ["TRIM_TOOL_HISTORY"] = "1"

sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv

# .env 탐색 순서: 현재 디렉토리 → 상위 proLmpa → week-06/proLmpa
for _env in [
    Path(__file__).parent / ".env",
    Path(__file__).parent.parent / "proLmpa" / ".env",
    Path(__file__).parent / ".." / ".." / "week-06" / "proLmpa" / ".env",
]:
    if _env.exists():
        load_dotenv(_env, override=False)
        break
load_dotenv(override=False)

# ── 핵심: setup_tracing을 agent import보다 먼저 호출 ──────────────────────
# TRIM_TOOL_HISTORY=1이면 _build_agent가 create_react_agent(langgraph)를 사용.
# LangChainInstrumentor는 그래프 컴파일 이전에 등록되어야 LLM 노드에 hook이 걸린다.
from tracing import setup_tracing
_TRACER, _TRACER_PROVIDER = setup_tracing("realestate-optimized2")

from langchain_core.messages import AIMessage, ToolMessage

from agent import run_scenario
from scenarios import SCENARIOS

LABEL = "optimized2"
MODEL_LABEL = os.environ.get("AGENT_MODEL", "anthropic:claude-haiku-4-5")
MAX_ROWS = int(os.environ.get("MAX_TOOL_ROWS", "20"))

# Haiku 단가 (캐시 포함, 추정치)
INPUT_PRICE_PER_MTOK = 0.80       # 일반 입력
CACHE_WRITE_PRICE_PER_MTOK = 1.00 # 캐시 쓰기
CACHE_READ_PRICE_PER_MTOK = 0.08  # 캐시 읽기
OUTPUT_PRICE_PER_MTOK = 4.00      # 출력


def extract_tokens(messages: list) -> tuple[int, int, int, int]:
    """(input_tokens, cache_write, cache_read, output_tokens) 반환."""
    input_tokens = cache_write = cache_read = output_tokens = 0
    for msg in messages:
        if isinstance(msg, AIMessage):
            u = (msg.response_metadata or {}).get("usage", {})
            input_tokens  += u.get("input_tokens", 0)
            cache_write   += u.get("cache_creation_input_tokens", 0)
            cache_read    += u.get("cache_read_input_tokens", 0)
            output_tokens += u.get("output_tokens", 0)
    return input_tokens, cache_write, cache_read, output_tokens


def calc_cost(input_tokens: int, cache_write: int, cache_read: int, output_tokens: int) -> float:
    return (
        input_tokens  / 1_000_000 * INPUT_PRICE_PER_MTOK +
        cache_write   / 1_000_000 * CACHE_WRITE_PRICE_PER_MTOK +
        cache_read    / 1_000_000 * CACHE_READ_PRICE_PER_MTOK +
        output_tokens / 1_000_000 * OUTPUT_PRICE_PER_MTOK
    )


def count_tool_calls(messages: list) -> list[dict]:
    calls = []
    for msg in messages:
        if isinstance(msg, AIMessage):
            for tc in (getattr(msg, "tool_calls", []) or []):
                calls.append({"name": tc.get("name", ""), "args": tc.get("args", {})})
    return calls


def count_model_calls(messages: list) -> int:
    return sum(1 for m in messages if isinstance(m, AIMessage))


def get_final_answer(messages: list) -> str:
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            content = msg.content
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return "".join(
                    b.get("text", "") for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                )
    return "(응답 없음)"


def format_run_log(scenario: dict, runs: list, elapsed: float) -> str:
    lines = []
    lines.append("=" * 72)
    lines.append(f"시나리오 {scenario['id']} | {scenario['bundle']} | {scenario['type']}")
    lines.append(f"[설명] {scenario['desc']}")
    lines.append(f"[모델] {MODEL_LABEL}  [MAX_TOOL_ROWS] {MAX_ROWS}  [캐시/필드트림/히스토리트림] ON")
    lines.append("")

    total_input = 0
    total_cache_write = 0
    total_cache_read = 0
    total_output = 0

    for i, run in enumerate(runs):
        step_label = f"[단계 {i+1}]" if len(runs) > 1 else "[단계 1]"
        lines.append(f"{step_label} 쿼리: {run['query']}")

        msgs = run["messages"]
        tool_calls = count_tool_calls(msgs)
        model_calls = count_model_calls(msgs)
        inp, cw, cr, out = extract_tokens(msgs)
        total_input += inp
        total_cache_write += cw
        total_cache_read += cr
        total_output += out

        lines.append(f"[Tool 호출 순서 — 총 {len(tool_calls)}건]")
        for j, tc in enumerate(tool_calls, 1):
            args_str = str(tc["args"])[:120]
            lines.append(f"  ({j}) Tool: {tc['name']}")
            lines.append(f"      입력: {args_str}")

        if run.get("session_before") is None and run.get("session_after"):
            sa = run["session_after"]
            lines.append(f"[세션 상태 변화]  없음 → 저장됨 (지역: {sa.get('region_name')} ({sa.get('region_code')}), 월: {sa.get('year_month')})")
        elif run.get("session_before"):
            sb = run["session_before"]
            lines.append(f"[세션 상태]  유지됨 — 지역: {sb.get('region_name')} ({sb.get('region_code')}), 월: {sb.get('year_month')}")

        lines.append(f"[최종 응답]")
        lines.append(get_final_answer(msgs)[:600])
        lines.append(f"[종료 지점]  {'step_limit 도달' if run['hit_limit'] else '정상 완료 — 모델이 최종 응답 생성'}")
        lines.append(f"[모델 호출 수]  {model_calls}")
        lines.append(f"[Tool 호출 수]  {len(tool_calls)}")
        lines.append(f"[토큰] 입력={inp}  캐시쓰기={cw}  캐시읽기={cr}  출력={out}")
        lines.append("")

    cost = calc_cost(total_input, total_cache_write, total_cache_read, total_output)
    lines.append(f"[전체 토큰] 입력={total_input}  캐시쓰기={total_cache_write}  캐시읽기={total_cache_read}  출력={total_output}")
    lines.append(
        f"[추정 비용] ${cost:.6f} USD  "
        f"(Haiku+캐시: 입력 ${INPUT_PRICE_PER_MTOK}/MTok, "
        f"캐시쓰기 ${CACHE_WRITE_PRICE_PER_MTOK}/MTok, "
        f"캐시읽기 ${CACHE_READ_PRICE_PER_MTOK}/MTok, "
        f"출력 ${OUTPUT_PRICE_PER_MTOK}/MTok — 추정치)"
    )
    lines.append(f"[전체 실행 시간]  {elapsed:.2f}s")
    lines.append("[목표 달성 여부]  < 사람이 판정 후 기록 >")
    lines.append("[판정 근거]  < >")
    return "\n".join(lines)


def main():
    # 모듈 레벨에서 이미 초기화됨 (agent import 이전에 호출)
    tracer = _TRACER

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_lines = [
        f"# 최적화2 실행 기록 (week-07 — {LABEL})",
        f"- 실행 시각: {now}",
        f"- 모델: {MODEL_LABEL}",
        f"- MAX_TOOL_ROWS: {MAX_ROWS}",
        f"- 적용 기법: 시스템프롬프트압축 + 필드축소(TRIM_FIELDS) + 프롬프트캐싱(USE_PROMPT_CACHE) + 히스토리트리밍(TRIM_TOOL_HISTORY)",
        "",
        "────────────────────────────────────────",
        "",
    ]

    for scenario in SCENARIOS:
        print(f"\n실행 중 → [{scenario['id']}] {scenario['desc']}")

        env_backup = {}
        for k, v in scenario.get("env_override", {}).items():
            env_backup[k] = os.environ.get(k)
            os.environ[k] = v

        t0 = time.time()
        result = run_scenario(scenario, tracer=tracer)
        elapsed = time.time() - t0

        for k, v in env_backup.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

        log_lines.append(format_run_log(scenario, result["runs"], elapsed))
        log_lines.append("")

    out_path = Path(__file__).parent / "optimized2_log.md"
    out_path.write_text("\n".join(log_lines), encoding="utf-8")
    print(f"\n최적화2 로그 저장 완료 → {out_path}")

    # 프로세스 종료 전 미발송 span을 모두 flush
    if _TRACER_PROVIDER:
        _TRACER_PROVIDER.shutdown()


if __name__ == "__main__":
    main()
