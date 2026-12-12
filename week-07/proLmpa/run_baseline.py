"""
run_baseline.py — 기준선 실행.

환경: AGENT_MODEL=anthropic:claude-sonnet-4-6, MAX_TOOL_ROWS=100
Phoenix 프로젝트: realestate-baseline
출력: baseline_log.md
"""

import os
import sys
import time
from datetime import datetime
from pathlib import Path

# 기준선 환경 설정 (임포트 전에 설정해야 tools.py의 _MAX_ROWS가 올바르게 초기화됨)
os.environ.setdefault("AGENT_MODEL", "anthropic:claude-sonnet-4-6")
os.environ.setdefault("MAX_TOOL_ROWS", "100")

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

from langchain_core.messages import AIMessage, ToolMessage

from agent import run_scenario
from scenarios import SCENARIOS
from tracing import setup_tracing

LABEL = "baseline"
MODEL_LABEL = os.environ.get("AGENT_MODEL", "anthropic:claude-sonnet-4-6")
MAX_ROWS = int(os.environ.get("MAX_TOOL_ROWS", "100"))

# Sonnet 단가 (추정, 실제 청구와 구분)
INPUT_PRICE_PER_MTOK = 3.00
OUTPUT_PRICE_PER_MTOK = 15.00


def extract_tokens(messages: list) -> tuple[int, int]:
    """AIMessage.response_metadata에서 input/output 토큰 합산."""
    input_tokens = 0
    output_tokens = 0
    for msg in messages:
        if isinstance(msg, AIMessage):
            usage = (msg.response_metadata or {}).get("usage", {})
            input_tokens += usage.get("input_tokens", 0)
            output_tokens += usage.get("output_tokens", 0)
    return input_tokens, output_tokens


def calc_cost(input_tokens: int, output_tokens: int) -> float:
    """추정 비용 계산 (USD)."""
    return (input_tokens / 1_000_000 * INPUT_PRICE_PER_MTOK +
            output_tokens / 1_000_000 * OUTPUT_PRICE_PER_MTOK)


def count_tool_calls(messages: list) -> list[dict]:
    """AIMessage에서 tool_calls 목록 추출."""
    calls = []
    for msg in messages:
        if isinstance(msg, AIMessage):
            for tc in (getattr(msg, "tool_calls", []) or []):
                calls.append({"name": tc.get("name", ""), "args": tc.get("args", {})})
    return calls


def count_model_calls(messages: list) -> int:
    return sum(1 for m in messages if isinstance(m, AIMessage))


def get_final_answer(messages: list) -> str:
    """마지막 AIMessage 텍스트를 반환."""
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
    lines.append(f"[모델] {MODEL_LABEL}  [MAX_TOOL_ROWS] {MAX_ROWS}")
    lines.append("")

    total_input = 0
    total_output = 0

    for i, run in enumerate(runs):
        step_label = f"[단계 {i+1}]" if len(runs) > 1 else "[단계 1]"
        lines.append(f"{step_label} 쿼리: {run['query']}")

        msgs = run["messages"]
        tool_calls = count_tool_calls(msgs)
        model_calls = count_model_calls(msgs)
        inp, out = extract_tokens(msgs)
        total_input += inp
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
        lines.append(f"[토큰] 입력={inp}  출력={out}")
        lines.append("")

    cost = calc_cost(total_input, total_output)
    lines.append(f"[전체 토큰] 입력={total_input}  출력={total_output}")
    lines.append(f"[추정 비용] ${cost:.6f} USD  (Sonnet: 입력 ${INPUT_PRICE_PER_MTOK}/MTok, 출력 ${OUTPUT_PRICE_PER_MTOK}/MTok — 추정치)")
    lines.append(f"[전체 실행 시간]  {elapsed:.2f}s")
    lines.append("[목표 달성 여부]  < 사람이 판정 후 기록 >")
    lines.append("[판정 근거]  < >")
    return "\n".join(lines)


def main():
    tracer, tracer_provider = setup_tracing("realestate-baseline")

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_lines = [
        f"# 기준선 실행 기록 (week-07 — {LABEL})",
        f"- 실행 시각: {now}",
        f"- 모델: {MODEL_LABEL}",
        f"- MAX_TOOL_ROWS: {MAX_ROWS}",
        "",
        "────────────────────────────────────────",
        "",
    ]

    for scenario in SCENARIOS:
        print(f"\n실행 중 → [{scenario['id']}] {scenario['desc']}")

        # 시나리오별 환경 오버라이드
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

    out_path = Path(__file__).parent / "baseline_log.md"
    out_path.write_text("\n".join(log_lines), encoding="utf-8")
    print(f"\n기준선 로그 저장 완료 → {out_path}")

    if tracer_provider:
        tracer_provider.shutdown()


if __name__ == "__main__":
    main()
