"""
tracing.py — Arize Phoenix 관측 초기화.

Phoenix 로컬 서버(http://localhost:6006)에 LangChain 계측을 등록한다.
"""

from opentelemetry import trace


def setup_tracing(project_name: str):
    """Phoenix register() + LangChainInstrumentor를 초기화하고 (tracer, provider)를 반환한다.

    Args:
        project_name: Phoenix UI에 표시될 프로젝트 이름.

    Returns:
        (opentelemetry.trace.Tracer, tracer_provider | None) 튜플.
        tracer_provider는 프로세스 종료 전 .shutdown()으로 span을 flush해야 한다.
        Phoenix 연결 실패 시 provider는 None.
    """
    tracer_provider = None
    try:
        from phoenix.otel import register
        from openinference.instrumentation.langchain import LangChainInstrumentor

        tracer_provider = register(
            project_name=project_name,
            endpoint="http://localhost:6006/v1/traces",
        )
        LangChainInstrumentor().instrument(tracer_provider=tracer_provider)
        print(f"[tracing] Phoenix 연결 완료 — 프로젝트: {project_name}")
    except Exception as e:
        # Phoenix 서버가 없어도 에이전트 실행은 계속
        print(f"[tracing] Phoenix 연결 실패 (비필수): {e}")

    return trace.get_tracer(__name__), tracer_provider
