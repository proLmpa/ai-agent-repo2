"""
scenarios.py — 기준선·최적화 공통 테스트 시나리오 정의.

B-0: 마포구 2024년 10월 매매 (목표 달성 가능)
B-1: API 오류 → 재시도 (SIMULATE_API_FAIL_ONCE=1)
M-1: 멀티스텝 세션 연속 (step1 매매 → step2 전세 비교)
"""

GLOBAL_STEP_LIMIT = 20

SCENARIOS = [
    {
        "id": "B-0",
        "bundle": "실행 통제",
        "type": "목표 달성 가능 / 정상",
        "desc": "마포구 2024년 10월 매매 정상 조회 — API 직접 호출, 목표 달성 기대",
        "env_override": {},
        "steps": [
            {
                "query": "마포구에서 2024년 10월 아파트 매매 거래 사례를 보여줘.",
                "thread_id": "w7_b0",
                "step_limit": GLOBAL_STEP_LIMIT,
            }
        ],
    },
    {
        "id": "B-1",
        "bundle": "실행 통제",
        "type": "API 오류 → 재시도 / 정상",
        "desc": "SIMULATE_API_FAIL_ONCE=1 — 첫 번째 호출 강제 실패, 재시도 1회 후 성공 기대",
        "env_override": {"SIMULATE_API_FAIL_ONCE": "1"},
        "steps": [
            {
                "query": "마포구에서 2024년 10월 아파트 매매 거래 사례를 보여줘.",
                "thread_id": "w7_b1",
                "step_limit": GLOBAL_STEP_LIMIT,
            }
        ],
    },
    {
        "id": "M-1",
        "bundle": "작업 맥락",
        "type": "멀티스텝 세션 연속 / 정상",
        "desc": "thread_A step1: 마포구 매매 → 세션 저장 → step2: 같은 지역 전세 비교",
        "env_override": {},
        "steps": [
            {
                "query": "마포구에서 2024년 10월 아파트 매매 거래 사례를 보여줘.",
                "thread_id": "w7_m1_threadA",
                "step_limit": GLOBAL_STEP_LIMIT,
            },
            {
                "query": "전세도 보여줘.",
                "thread_id": "w7_m1_threadA",
                "step_limit": GLOBAL_STEP_LIMIT,
            },
        ],
    },
]
