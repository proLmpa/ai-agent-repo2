"""
API tool functions for the Korean real estate agent.

Each function is registered as a LangChain tool via its docstring.
API keys are loaded from environment variables — never hardcoded here.

week-07: MAX_TOOL_ROWS 환경변수로 최대 행 수 제어 (기본값: 100).
"""

import os
import time
import xml.etree.ElementTree as ET
from datetime import datetime

import requests
from langchain_core.tools import tool

# week-07: 환경변수로 최대 행 수 제어
_MAX_ROWS = int(os.environ.get("MAX_TOOL_ROWS", "100"))

# 기법 2: 분석 불필요 필드 제거 (TRIM_FIELDS=1 시 활성화)
_TRIM_FIELDS = os.environ.get("TRIM_FIELDS", "0") == "1"


def _http_get_with_retry(url: str, params: dict, max_retries: int = 3) -> tuple:
    """재시도 포함 HTTP GET. (response, retry_count, call_time_str, elapsed_sec) 반환.

    SIMULATE_API_FAIL_ONCE=1 환경변수 설정 시 첫 번째 시도를 강제 실패시켜
    재시도 동작을 재현 가능하게 검증할 수 있다.
    """
    simulate_fail = os.environ.get("SIMULATE_API_FAIL_ONCE", "0") == "1"
    first_attempt = True

    for attempt in range(max_retries):
        call_time_str = datetime.now().strftime("%H:%M:%S")
        start = time.time()
        try:
            if simulate_fail and first_attempt:
                first_attempt = False
                # 환경변수를 즉시 해제해 두 번째 호출은 정상 진행
                os.environ.pop("SIMULATE_API_FAIL_ONCE", None)
                raise requests.exceptions.RequestException("시뮬레이션된 일시적 API 오류")
            response = requests.get(url, params=params, timeout=10)
            elapsed = time.time() - start
            return response, attempt, call_time_str, elapsed
        except requests.exceptions.RequestException:
            elapsed = time.time() - start
            if attempt >= max_retries - 1:
                raise
            time.sleep(1)

    raise RuntimeError("재시도 초과")


@tool
def search_apartment_rentals(
    region_code: str,
    year_month: str,
    deal_type: str = "전체",
    num_of_rows: int = None,
) -> str:
    """아파트 전월세 실거래가를 조회합니다.

    국토교통부 실거래가 공개시스템 API를 사용해 특정 지역과 계약월의
    아파트 전세·월세 실거래 내역을 반환합니다.

    Args:
        region_code: 법정동코드 앞 5자리 (예: 서울 종로구 → 11110,
                     서울 마포구 → 11440, 서울 성동구 → 11200)
        year_month:  계약년월 6자리 (예: 202410)
        deal_type:   "전세", "월세", "전체" 중 하나 (기본값: "전체")
        num_of_rows: 최대 조회 건수 (기본값: 환경변수 MAX_TOOL_ROWS, 없으면 100)

    Returns:
        조회 결과 텍스트. 거래 없으면 "조회된 거래가 없습니다."
    """
    if num_of_rows is None:
        num_of_rows = _MAX_ROWS

    api_key = os.environ.get("MOLIT_API_KEY", "")
    url = "https://apis.data.go.kr/1613000/RTMSDataSvcAptRent/getRTMSDataSvcAptRent"
    params = {
        "serviceKey": api_key,
        "LAWD_CD": region_code,
        "DEAL_YMD": year_month,
        "numOfRows": num_of_rows,
        "pageNo": 1,
    }

    try:
        response, retry_count, call_time_str, elapsed = _http_get_with_retry(url, params)
    except requests.exceptions.RequestException as e:
        return f"[재시도 {3}회 모두 실패] 오류: {e}"

    try:
        root = ET.fromstring(response.text)
    except ET.ParseError as e:
        return f"XML 파싱 오류: {e}\n응답 내용: {response.text[:300]}"

    result_code = root.findtext(".//resultCode", "")
    if result_code and result_code.lstrip("0"):  # "00", "000" 모두 성공으로 처리
        result_msg = root.findtext(".//resultMsg", "")
        return f"API 오류 (코드 {result_code}): {result_msg}"

    items = root.findall(".//item")
    if not items:
        return "조회된 거래가 없습니다."

    # 거래 유형 필터
    if deal_type in ("전세", "월세"):
        filtered = []
        for item in items:
            monthly_rent = item.findtext("monthlyRent", "0") or "0"
            is_jeonse = monthly_rent.strip() == "0"
            if deal_type == "전세" and is_jeonse:
                filtered.append(item)
            elif deal_type == "월세" and not is_jeonse:
                filtered.append(item)
        if not filtered:
            return f"조회 결과는 있으나 '{deal_type}' 거래 유형에 해당하는 건이 없습니다."
        items = filtered

    total_count = root.findtext(".//totalCount", str(len(items)))
    retry_str = ""
    if retry_count > 0:
        retry_str = f"[{retry_count}회 후 성공] "

    header = (
        f"{retry_str}호출시각={call_time_str} / 소요={elapsed:.2f}s / HTTP {response.status_code}\n"
        f"[아파트 전월세 실거래가] 지역코드={region_code} / 계약월={year_month}"
        f" / 조건={deal_type} / 전월세 합산 전체{total_count}건(전세+월세) 중 {len(items)}건 표시 | "
    )
    rows = []
    for item in items:
        umd = item.findtext("umdNm", "")
        apt = item.findtext("aptNm", "")
        area = item.findtext("excluUseAr", "")
        floor_ = item.findtext("floor", "")
        yr = item.findtext("dealYear", "")
        mo = item.findtext("dealMonth", "")
        day = item.findtext("dealDay", "")
        deposit = item.findtext("deposit", "")
        monthly_rent = item.findtext("monthlyRent", "0") or "0"
        build_yr = item.findtext("buildYear", "")
        deal_kind = "전세" if monthly_rent.strip() == "0" else "월세"

        rent_str = f"보증금 {deposit.strip()}만원" if deal_kind == "전세" else f"보증금 {deposit.strip()}만원 / 월세 {monthly_rent.strip()}만원"
        if _TRIM_FIELDS:
            rows.append(
                f"법정동={umd} 아파트명={apt} 전용면적(㎡)={area} 층={floor_}층 ({build_yr}년) | "
                f"{rent_str} | 계약일={yr}/{mo}/{day}"
            )
        else:
            rows.append(
                f"법정동={umd} 아파트명={apt} 전용면적(㎡)={area} 층({floor_}층 ({build_yr}건축년도년) | "
                f"거래유형={deal_kind} | {rent_str} | 계약일={yr}/{mo}/{day}"
            )

    return header + "\n".join(rows)


@tool
def search_apartment_sales(
    region_code: str,
    year_month: str,
    num_of_rows: int = None,
) -> str:
    """아파트 매매 실거래가를 조회합니다.

    국토교통부 실거래가 공개시스템 API를 사용해 특정 지역과 계약월의
    아파트 매매 실거래 내역을 반환합니다.

    Args:
        region_code: 법정동코드 앞 5자리 (예: 서울 종로구 → 11110,
                     서울 마포구 → 11440, 서울 강남구 → 11680)
        year_month:  계약년월 6자리 (예: 202410)
        num_of_rows: 최대 조회 건수 (기본값: 환경변수 MAX_TOOL_ROWS, 없으면 100)

    Returns:
        조회 결과 텍스트. 거래 없으면 "조회된 거래가 없습니다."
    """
    if num_of_rows is None:
        num_of_rows = _MAX_ROWS

    api_key = os.environ.get("MOLIT_API_KEY", "")
    url = "https://apis.data.go.kr/1613000/RTMSDataSvcAptTrade/getRTMSDataSvcAptTrade"
    params = {
        "serviceKey": api_key,
        "LAWD_CD": region_code,
        "DEAL_YMD": year_month,
        "numOfRows": num_of_rows,
        "pageNo": 1,
    }

    try:
        response, retry_count, call_time_str, elapsed = _http_get_with_retry(url, params)
    except requests.exceptions.RequestException as e:
        return f"[재시도 {3}회 모두 실패] 오류: {e}"

    try:
        root = ET.fromstring(response.text)
    except ET.ParseError as e:
        return f"XML 파싱 오류: {e}\n응답 내용: {response.text[:300]}"

    result_code = root.findtext(".//resultCode", "")
    if result_code and result_code.lstrip("0"):  # "00", "000" 모두 성공으로 처리
        result_msg = root.findtext(".//resultMsg", "")
        return f"API 오류 (코드 {result_code}): {result_msg}"

    items = root.findall(".//item")
    if not items:
        return "조회된 거래가 없습니다."

    # 해제 거래 제외
    valid_items = [
        item for item in items
        if (item.findtext("cdealType", "") or "").strip() != "해제"
    ]
    if not valid_items:
        return "조회 결과는 있으나 유효한 매매 거래(해제 제외)가 없습니다."

    total_count = root.findtext(".//totalCount", str(len(items)))
    retry_str = ""
    if retry_count > 0:
        retry_str = f"[{retry_count}회 후 성공] "

    header = (
        f"{retry_str}호출시각={call_time_str} / 소요={elapsed:.2f}s / HTTP {response.status_code}\n"
        f"[아파트 매매 실거래가] 지역코드={region_code} / 계약월={year_month}"
        f" / 전체{total_count}건 중 {len(valid_items)}건 표시 (해제 거래 제외) | "
    )
    rows = []
    for item in valid_items:
        umd = item.findtext("umdNm", "")
        apt = item.findtext("aptNm", "")
        area = item.findtext("excluUseAr", "")
        floor_ = item.findtext("floor", "")
        yr = item.findtext("dealYear", "")
        mo = item.findtext("dealMonth", "")
        day = item.findtext("dealDay", "")
        amount = item.findtext("dealAmount", "")
        dealing_gbn = item.findtext("dealingGbn", "")
        build_yr = item.findtext("buildYear", "")
        seller = item.findtext("slerGbn", "")
        buyer = item.findtext("buyerGbn", "")
        if _TRIM_FIELDS:
            rows.append(
                f"법정동={umd} 아파트명={apt} 전용면적(㎡)={area} 층={floor_}층 ({build_yr}년) | "
                f"거래금액={amount.strip()}만원 | 계약일={yr}/{mo}/{day}"
            )
        else:
            rows.append(
                f"법정동={umd} 아파트명={apt} 전용면적(㎡)={area} 층({floor_}층 ({build_yr}건축년도년) | "
                f"거래금액(만원)={amount.strip()}만원 | 거래유형={dealing_gbn} | "
                f"매도 {seller} → 매수 {buyer} | 계약일={yr}/{mo}/{day}"
            )

    return header + "\n".join(rows)


@tool
def list_statistics_tables(keyword: str = "") -> str:
    """한국부동산원에서 제공하는 부동산 통계표 목록을 조회합니다.

    통계 데이터를 조회하기 전에 반드시 이 Tool을 먼저 호출해 적절한
    통계표 ID(STATBL_ID)와 주기코드(DTACYCLE_CD)를 확인합니다.

    Args:
        keyword: 통계표명에서 검색할 키워드 (예: "아파트", "매매", "전세").
                 빈 문자열이면 전체 목록을 반환합니다.

    Returns:
        통계표 ID, 통계표명, 주기코드, 주기명, 자료 시작·종료년도를 포함한
        목록 텍스트. 이후 get_statistics_data에서 STATBL_ID와 DTACYCLE_CD를 사용.
    """
    api_key = os.environ.get("KREB_API_KEY", "")
    url = "https://www.reb.or.kr/r-one/openapi/SttsApiTbl.do"
    params = {
        "serviceKey": api_key,
        "numOfRows": _MAX_ROWS,
        "pageNo": 1,
        "type": "xml",
    }
    if keyword:
        params["STATBL_NM"] = keyword

    try:
        response, retry_count, call_time_str, elapsed = _http_get_with_retry(url, params)
    except requests.exceptions.RequestException as e:
        return f"[재시도 {3}회 모두 실패] 오류: {e}"

    try:
        root = ET.fromstring(response.text)
    except ET.ParseError as e:
        return f"XML 파싱 오류: {e}\n응답 내용: {response.text[:300]}"

    code = root.findtext(".//CODE") or root.findtext(".//code", "")
    if code and code.lstrip("0") and code.upper() != "SUCCESS":
        msg = root.findtext(".//MESSAGE") or root.findtext(".//message", "")
        return f"API 오류 (코드 {code}): {msg}"

    rows = root.findall(".//row")
    if not rows:
        if keyword:
            return f"'{keyword}'에 해당하는 통계표가 없습니다."
        return "조회된 통계표가 없습니다."

    retry_str = f"[{retry_count}회 후 성공] " if retry_count > 0 else ""
    header = (
        f"{retry_str}호출시각={call_time_str} / 소요={elapsed:.2f}s / HTTP {response.status_code}\n"
        f"[한국부동산원 통계표 목록] 키워드='{keyword}' / {len(rows)}건 | "
    )
    lines = []
    for row in rows:
        statbl_id = row.findtext("STATBL_ID", "")
        statbl_nm = row.findtext("STATBL_NM", "")
        dtacycle_nm = row.findtext("DTACYCLE_NM", "")
        dtacycle_cd = row.findtext("DTACYCLE_CD", "")
        start_yy = row.findtext("DATA_START_YY", "")
        end_yy = row.findtext("DATA_END_YY", "")
        lines.append(
            f"- STATBL_ID={statbl_id} | {statbl_nm} | 주기: {dtacycle_nm}({dtacycle_cd}) | 기간: {start_yy}~{end_yy}"
        )

    return header + "\n".join(lines)


@tool
def get_statistics_data(
    statbl_id: str,
    dtacycle_cd: str,
    start_wrttime: str,
    end_wrttime: str,
) -> str:
    """한국부동산원 특정 통계표의 실제 데이터를 조회합니다.

    list_statistics_tables로 확인한 STATBL_ID와 DTACYCLE_CD를 사용합니다.
    결과에 포함된 CLS_FULLNM(분류 전체명)을 보고 필요한 지역·항목을 직접 판단하십시오.

    Args:
        statbl_id:     통계표 ID (list_statistics_tables 결과에서 확인)
        dtacycle_cd:   주기코드 (예: "MM" 월간, "QY" 분기, "YY" 연간)
        start_wrttime: 자료작성 시점 시작 (예: "202401")
        end_wrttime:   자료작성 시점 종료 (예: "202410")

    Returns:
        통계 데이터 텍스트.
    """
    api_key = os.environ.get("KREB_API_KEY", "")
    url = "https://www.reb.or.kr/r-one/openapi/SttsApiTblData.do"
    params = {
        "serviceKey": api_key,
        "numOfRows": _MAX_ROWS,
        "pageNo": 1,
        "type": "xml",
        "STATBL_ID": statbl_id,
        "DTACYCLE_CD": dtacycle_cd,
        "START_WRTTIME": start_wrttime,
        "END_WRTTIME": end_wrttime,
    }

    try:
        response, retry_count, call_time_str, elapsed = _http_get_with_retry(url, params)
    except requests.exceptions.RequestException as e:
        return f"[재시도 {3}회 모두 실패] 오류: {e}"

    try:
        root = ET.fromstring(response.text)
    except ET.ParseError as e:
        return f"XML 파싱 오류: {e}\n응답 내용: {response.text[:300]}"

    code = root.findtext(".//CODE") or root.findtext(".//code", "")
    if code and code.lstrip("0") and code.upper() != "SUCCESS":
        msg = root.findtext(".//MESSAGE") or root.findtext(".//message", "")
        return f"API 오류 (코드 {code}): {msg}"

    rows = root.findall(".//row")
    if not rows:
        return "조회된 통계 데이터가 없습니다."

    retry_str = f"[{retry_count}회 후 성공] " if retry_count > 0 else ""
    header = (
        f"{retry_str}호출시각={call_time_str} / 소요={elapsed:.2f}s / HTTP {response.status_code}\n"
        f"[한국부동산원 통계] STATBL_ID={statbl_id} / 주기={dtacycle_cd} / {len(rows)}건 | "
    )
    lines = []
    for row in rows:
        wrttime = row.findtext("WRTTIME_DESC", "")
        cls_full = row.findtext("CLS_FULLNM", "")
        cls_nm = row.findtext("CLS_NM", "")
        itm_nm = row.findtext("ITM_NM", "")
        dta_val = row.findtext("DTA_VAL", "")
        ui_nm = row.findtext("UI_NM", "")
        lines.append(f"- [{wrttime}] {cls_full} > {cls_nm} > {itm_nm} : {dta_val} {ui_nm}")

    return header + "\n".join(lines)
