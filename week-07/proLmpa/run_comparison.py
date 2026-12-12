"""
run_comparison.py — baseline_log.md / optimized_log.md / optimized2_log.md를 파싱해
comparison.md 생성.

토큰·비용·모델 호출 수·실행 시간을 3-way 비교하고 절감액/절감률을 계산한다.
"""

import re
import sys
from pathlib import Path

BASE_DIR = Path(__file__).parent

# 단가 (추정치)
SONNET_INPUT = 3.00    # USD/MTok
SONNET_OUTPUT = 15.00  # USD/MTok
HAIKU_INPUT = 0.80     # USD/MTok
HAIKU_OUTPUT = 4.00    # USD/MTok
HAIKU_CACHE_WRITE = 1.00  # USD/MTok
HAIKU_CACHE_READ = 0.08   # USD/MTok

SCENARIO_IDS = ["B-0", "B-1", "M-1"]


def parse_log(path: Path) -> dict:
    """로그 파일을 파싱해 시나리오별 지표를 반환.

    Returns:
        {
            "B-0": {"input_tokens": int, "cache_write": int, "cache_read": int,
                     "output_tokens": int, "cost": float,
                     "model_calls": int, "tool_calls": int, "elapsed": float,
                     "hit_limit": bool, "model": str, "max_rows": int},
            ...
        }
    """
    if not path.exists():
        return {}

    text = path.read_text(encoding="utf-8")
    results = {}

    # 모델과 MAX_TOOL_ROWS 추출 (헤더에서)
    model_m = re.search(r"- 모델: (.+)", text)
    rows_m = re.search(r"- MAX_TOOL_ROWS: (\d+)", text)
    global_model = model_m.group(1).strip() if model_m else "unknown"
    global_max_rows = int(rows_m.group(1)) if rows_m else 100

    # 각 시나리오 블록 분리
    blocks = re.split(r"={72}", text)
    for block in blocks:
        sid_m = re.search(r"시나리오 (B-\d+|M-\d+)", block)
        if not sid_m:
            continue
        sid = sid_m.group(1)

        # 전체 토큰 — 캐시 포함 패턴 우선, 없으면 기본 패턴
        tok_cache_m = re.search(
            r"\[전체 토큰\] 입력=(\d+)\s+캐시쓰기=(\d+)\s+캐시읽기=(\d+)\s+출력=(\d+)", block
        )
        tok_m = re.search(r"\[전체 토큰\] 입력=(\d+)\s+출력=(\d+)", block)

        if tok_cache_m:
            input_tokens  = int(tok_cache_m.group(1))
            cache_write   = int(tok_cache_m.group(2))
            cache_read    = int(tok_cache_m.group(3))
            output_tokens = int(tok_cache_m.group(4))
        elif tok_m:
            input_tokens  = int(tok_m.group(1))
            cache_write   = 0
            cache_read    = 0
            output_tokens = int(tok_m.group(2))
        else:
            input_tokens = cache_write = cache_read = output_tokens = 0

        # 추정 비용
        cost_m = re.search(r"\[추정 비용\] \$([0-9.]+)", block)
        cost = float(cost_m.group(1)) if cost_m else 0.0

        # 모델 호출 수 (합산)
        model_calls = sum(int(x) for x in re.findall(r"\[모델 호출 수\]\s+(\d+)", block))

        # Tool 호출 수 (합산)
        tool_calls = sum(int(x) for x in re.findall(r"\[Tool 호출 수\]\s+(\d+)", block))

        # 실행 시간
        elapsed_m = re.search(r"\[전체 실행 시간\]\s+([0-9.]+)s", block)
        elapsed = float(elapsed_m.group(1)) if elapsed_m else 0.0

        # step_limit 도달 여부
        hit_limit = "step_limit 도달" in block

        results[sid] = {
            "input_tokens": input_tokens,
            "cache_write": cache_write,
            "cache_read": cache_read,
            "output_tokens": output_tokens,
            "cost": cost,
            "model_calls": model_calls,
            "tool_calls": tool_calls,
            "elapsed": elapsed,
            "hit_limit": hit_limit,
            "model": global_model,
            "max_rows": global_max_rows,
        }

    return results


def pct(before: float, after: float) -> str:
    if before == 0:
        return "N/A"
    ratio = (before - after) / before * 100
    sign = "-" if ratio >= 0 else "+"
    return f"{sign}{abs(ratio):.1f}%"


def build_comparison(baseline: dict, optimized: dict, optimized2: dict) -> str:
    lines = []
    lines.append("# Week-07 비용 최적화 비교 보고서")
    lines.append("")
    lines.append("## 환경 설정")
    lines.append("")
    lines.append("| 구분 | 모델 | MAX_TOOL_ROWS | 추가 기법 |")
    lines.append("|------|------|--------------|-----------|")
    b_first = next(iter(baseline.values()), {})
    o_first = next(iter(optimized.values()), {})
    o2_first = next(iter(optimized2.values()), {})
    lines.append(f"| 기준선 | {b_first.get('model', '?')} | {b_first.get('max_rows', '?')} | 없음 |")
    lines.append(f"| 최적화1 | {o_first.get('model', '?')} | {o_first.get('max_rows', '?')} | 없음 |")
    lines.append(f"| 최적화2 | {o2_first.get('model', '?')} | {o2_first.get('max_rows', '?')} | 프롬프트압축+필드축소+캐시+히스토리트리밍 |")
    lines.append("")
    lines.append("단가 (추정치, 실제 청구와 구분):")
    lines.append(f"- Sonnet: 입력 ${SONNET_INPUT}/MTok, 출력 ${SONNET_OUTPUT}/MTok")
    lines.append(f"- Haiku:  입력 ${HAIKU_INPUT}/MTok, 출력 ${HAIKU_OUTPUT}/MTok")
    lines.append(f"- Haiku 캐시: 쓰기 ${HAIKU_CACHE_WRITE}/MTok, 읽기 ${HAIKU_CACHE_READ}/MTok")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 시나리오별 비교")
    lines.append("")

    total_b_cost = 0.0
    total_o_cost = 0.0
    total_o2_cost = 0.0
    total_b_input = 0
    total_o_input = 0
    total_o2_input = 0
    total_b_output = 0
    total_o_output = 0
    total_o2_output = 0

    for sid in SCENARIO_IDS:
        b = baseline.get(sid, {})
        o = optimized.get(sid, {})
        o2 = optimized2.get(sid, {})

        if not b and not o and not o2:
            lines.append(f"### {sid} — 데이터 없음")
            lines.append("")
            continue

        lines.append(f"### {sid}")
        lines.append("")
        lines.append("| 지표 | 기준선(Sonnet+100) | 최적화1(Haiku+20) | 최적화2(+4기법) | 1→2 절감 |")
        lines.append("|------|-------------------|------------------|----------------|----------|")

        b_inp = b.get("input_tokens", 0)
        o_inp = o.get("input_tokens", 0)
        o2_inp = o2.get("input_tokens", 0)
        lines.append(f"| 입력 토큰 | {b_inp:,} | {o_inp:,} | {o2_inp:,} | {pct(o_inp, o2_inp)} |")

        o2_cw = o2.get("cache_write", 0)
        o2_cr = o2.get("cache_read", 0)
        if o2_cw or o2_cr:
            lines.append(f"| 캐시쓰기 토큰 | — | — | {o2_cw:,} | — |")
            lines.append(f"| 캐시읽기 토큰 | — | — | {o2_cr:,} | — |")

        b_out = b.get("output_tokens", 0)
        o_out = o.get("output_tokens", 0)
        o2_out = o2.get("output_tokens", 0)
        lines.append(f"| 출력 토큰 | {b_out:,} | {o_out:,} | {o2_out:,} | {pct(o_out, o2_out)} |")

        b_cost = b.get("cost", 0.0)
        o_cost = o.get("cost", 0.0)
        o2_cost = o2.get("cost", 0.0)
        savings_1_2 = o_cost - o2_cost
        lines.append(
            f"| 추정 비용 (USD) | ${b_cost:.6f} | ${o_cost:.6f} | ${o2_cost:.6f} "
            f"| ${savings_1_2:.6f} ({pct(o_cost, o2_cost)}) |"
        )

        b_mc = b.get("model_calls", 0)
        o_mc = o.get("model_calls", 0)
        o2_mc = o2.get("model_calls", 0)
        lines.append(f"| 모델 호출 수 | {b_mc} | {o_mc} | {o2_mc} | {pct(o_mc, o2_mc)} |")

        b_tc = b.get("tool_calls", 0)
        o_tc = o.get("tool_calls", 0)
        o2_tc = o2.get("tool_calls", 0)
        lines.append(f"| Tool 호출 수 | {b_tc} | {o_tc} | {o2_tc} | {pct(o_tc, o2_tc)} |")

        b_el = b.get("elapsed", 0.0)
        o_el = o.get("elapsed", 0.0)
        o2_el = o2.get("elapsed", 0.0)
        lines.append(f"| 실행 시간 (s) | {b_el:.2f} | {o_el:.2f} | {o2_el:.2f} | {pct(o_el, o2_el)} |")

        b_hit = "Y (미완료)" if b.get("hit_limit") else "N (완료)"
        o_hit = "Y (미완료)" if o.get("hit_limit") else "N (완료)"
        o2_hit = "Y (미완료)" if o2.get("hit_limit") else "N (완료)"
        lines.append(f"| step_limit 도달 | {b_hit} | {o_hit} | {o2_hit} | — |")
        lines.append("")
        lines.append("목표 달성 여부: 기준선=< 사람이 판정 >, 최적화1=< 사람이 판정 >, 최적화2=< 사람이 판정 >")
        lines.append("")

        total_b_cost += b_cost
        total_o_cost += o_cost
        total_o2_cost += o2_cost
        total_b_input += b_inp
        total_o_input += o_inp
        total_o2_input += o2_inp
        total_b_output += b_out
        total_o_output += o_out
        total_o2_output += o2_out

    lines.append("---")
    lines.append("")
    lines.append("## 전체 합산")
    lines.append("")
    lines.append("| 지표 | 기준선(Sonnet+100) | 최적화1(Haiku+20) | 최적화2(+4기법) | 1→2 절감 |")
    lines.append("|------|-------------------|------------------|----------------|----------|")
    lines.append(
        f"| 입력 토큰 합계 | {total_b_input:,} | {total_o_input:,} | {total_o2_input:,} "
        f"| {pct(total_o_input, total_o2_input)} |"
    )
    lines.append(
        f"| 출력 토큰 합계 | {total_b_output:,} | {total_o_output:,} | {total_o2_output:,} "
        f"| {pct(total_o_output, total_o2_output)} |"
    )
    total_savings_b_o = total_b_cost - total_o_cost
    total_savings_o_o2 = total_o_cost - total_o2_cost
    lines.append(
        f"| 추정 비용 합계 (USD) | ${total_b_cost:.6f} | ${total_o_cost:.6f} | ${total_o2_cost:.6f} "
        f"| ${total_savings_o_o2:.6f} ({pct(total_o_cost, total_o2_cost)}) |"
    )
    lines.append(f"| (기준선→최적화1 절감) | — | ${total_savings_b_o:.6f} ({pct(total_b_cost, total_o_cost)}) | — | — |")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 주의사항")
    lines.append("")
    lines.append("- 비용 수치는 추정값이며 실제 Anthropic 청구액과 다를 수 있습니다.")
    lines.append("- 절감으로 인정되는 조건: 비교 대상 모두 목표 달성(step_limit 미도달)인 경우.")
    lines.append("- 재시도·실패 비용 포함하여 계산합니다.")
    lines.append("- 캐시 비용(쓰기/읽기)은 optimized2에만 포함됩니다.")
    lines.append("- Phoenix UI(http://localhost:6006)에서 Trace 계층 확인 가능.")

    return "\n".join(lines)


def main():
    baseline_path = BASE_DIR / "baseline_log.md"
    optimized_path = BASE_DIR / "optimized_log.md"
    optimized2_path = BASE_DIR / "optimized2_log.md"

    if not baseline_path.exists():
        print(f"오류: {baseline_path} 없음. run_baseline.py를 먼저 실행하세요.")
        sys.exit(1)
    if not optimized_path.exists():
        print(f"오류: {optimized_path} 없음. run_optimized.py를 먼저 실행하세요.")
        sys.exit(1)

    has_optimized2 = optimized2_path.exists()
    if not has_optimized2:
        print(f"주의: {optimized2_path} 없음. 2-way 비교로 진행합니다.")

    print("로그 파싱 중...")
    baseline = parse_log(baseline_path)
    optimized = parse_log(optimized_path)
    optimized2 = parse_log(optimized2_path) if has_optimized2 else {}

    print(f"  기준선 시나리오: {list(baseline.keys())}")
    print(f"  최적화1 시나리오: {list(optimized.keys())}")
    if has_optimized2:
        print(f"  최적화2 시나리오: {list(optimized2.keys())}")

    report = build_comparison(baseline, optimized, optimized2)

    out_path = BASE_DIR / "comparison.md"
    out_path.write_text(report, encoding="utf-8")
    print(f"\n비교 보고서 저장 완료 → {out_path}")


if __name__ == "__main__":
    main()
