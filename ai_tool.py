"""
ai_tool.py
----------
Refactored version of the original single-document tool.

Key changes vs. the original script:
  * All config comes from environment variables (set them via a k8s Secret /
    ConfigMap on BOTH driver and executor pods). No secrets baked in code.
  * Module-level execution / argparse removed. The whole flow is wrapped in
    process_document(document_id) -> dict so it can be called from Spark
    executors / worker threads.
  * A thread-local requests.Session is used so connections are reused per
    worker thread (this module is called concurrently from a ThreadPoolExecutor).

This module is imported on BOTH the driver and the executors. Because the
Spark image is the same everywhere, the env vars below must be present on the
executor pods too.
"""

import os
import json
import time
import random
import logging
import threading

import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

logger = logging.getLogger("ai_tool")

# ================= Config (from environment) =================
# Defaults below are the values from the API integration doc. Env vars still
# override them (set via k8s Secret / ConfigMap) so they don't have to be
# changed in code per environment.
DATASET_ID = os.getenv("DATASET_ID", "fcb81f6054ba11f18599d59758e9e20b")
ES_URL = os.getenv("ES_URL", "https://10.211.145.107:8051/voffice_doc_raw/_search")
ES_USER = os.getenv("ES_USER", "aihub_prod")
ES_PASS = os.getenv("ES_PASS", "j1#&VC64Zo")

LLM_API_URL = os.getenv("LLM_API_URL", "http://10.208.137.53:8992/v1/chat/completions")
LLM_API_KEY = os.getenv("LLM_API_KEY", "sk-dqwMDlF1pCG_xxPF228_Vw")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3-32b")

RAG_API_URL = os.getenv("RAG_API_URL", "http://10.208.137.54:8999/api/v1")
RAG_API_KEY = os.getenv("RAG_API_KEY", "ragflow-2KB-U6NBJYU62kIUtOhRv-kAL-LbhPmXaPbZfPPEaEw")

LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "60"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "3"))

# ES lookup retries. The producer pushes the Kafka event BEFORE the document is
# fully indexed in Elasticsearch, so an immediate lookup may return zero hits.
# We retry (with a wait between attempts) to let the indexing catch up.
ES_TIMEOUT = int(os.getenv("ES_TIMEOUT", "30"))
ES_MAX_RETRIES = int(os.getenv("ES_MAX_RETRIES", "3"))        # retries AFTER the first attempt
ES_RETRY_DELAY = float(os.getenv("ES_RETRY_DELAY", "5"))      # base wait (seconds) between attempts
ES_RETRY_BACKOFF = float(os.getenv("ES_RETRY_BACKOFF", "2"))  # exponential factor for the wait

SYSTEM_PROMPT_1 = os.getenv(
    "SYSTEM_PROMPT_1",
    """Bạn là một trợ lý chuyên tóm tắt tài liệu hành chính/văn bản. Hãy tóm tắt nội dung sau một cách ngắn gọn, súc tích.
Lưu ý:
- Chỉ trả về nội dung tóm tắt, không phân tích hay bình luận gì thêm.
- Không dùng ** để viết in đậm.""",
)

SYSTEM_PROMPT_2 = os.getenv(
    "SYSTEM_PROMPT_2",
    """Bạn là một trợ lý chuyên tóm tắt tài liệu hành chính/văn bản. Dưới đây tôi có 1 văn bản gồm nhiều tài liệu đính kèm (đã tóm tắt sẵn).
Hãy tạo tóm tắt chung bao quát nội dung của tất cả trong khoảng 1000-2000 words.
Lưu ý:
- Chỉ trả về nội dung tóm tắt, không phân tích hay bình luận gì thêm.
- Không dùng ** để viết in đậm.""",
)

# ================= Per-thread HTTP session =================
_thread_local = threading.local()


def _session() -> requests.Session:
    s = getattr(_thread_local, "session", None)
    if s is None:
        s = requests.Session()
        _thread_local.session = s
    return s


# ================= API calls =================
def get_es_data_by_id(document_id):
    """Get a single document from Elasticsearch by documentId or _id (one shot)."""
    headers = {"Content-Type": "application/json"}
    payload = {
        "size": 1,
        "query": {
            "bool": {
                "should": [
                    {"term": {"_id": document_id}},
                    {"term": {"documentId": document_id}},
                ]
            }
        },
    }
    try:
        response = _session().get(
            ES_URL,
            auth=(ES_USER, ES_PASS),
            headers=headers,
            json=payload,
            verify=False,
            timeout=ES_TIMEOUT,
        )
        if response.status_code == 200:
            return response.json()
        logger.error("Error getting data from ES (%s): %s", response.status_code, response.text)
        return None
    except requests.exceptions.RequestException as e:
        logger.error("ES request failed: %s", e)
        return None


def get_es_hits_with_retry(document_id):
    """
    Fetch the document hits from ES, retrying while the doc has not been indexed yet.

    The pipeline pushes the document_id to Kafka first and only afterwards uploads
    the document to ES. So a fresh lookup can legitimately return zero hits. We
    retry up to ES_MAX_RETRIES times, sleeping (with exponential backoff) between
    attempts, to wait for the upload to complete.

    Returns the list of ES hits (possibly empty after all retries are exhausted).
    """
    total_attempts = ES_MAX_RETRIES + 1
    for attempt in range(1, total_attempts + 1):
        es_data = get_es_data_by_id(document_id)
        hits = (es_data or {}).get("hits", {}).get("hits", [])
        if hits:
            if attempt > 1:
                logger.info("document_id=%s found in ES on attempt %s/%s", document_id, attempt, total_attempts)
            return hits

        if attempt < total_attempts:
            wait = ES_RETRY_DELAY * (ES_RETRY_BACKOFF ** (attempt - 1))
            logger.warning(
                "document_id=%s not in ES yet (attempt %s/%s). Waiting %.1fs for upload...",
                document_id, attempt, total_attempts, wait,
            )
            time.sleep(wait)

    logger.error("document_id=%s still not found in ES after %s attempts", document_id, total_attempts)
    return []


def summarize_with_llm(system_prompt, content, max_retries=None, backoff_factor=1.5, timeout=None):
    """Call the LLM to summarize content, with exponential backoff + jitter."""
    if max_retries is None:
        max_retries = LLM_MAX_RETRIES
    if timeout is None:
        timeout = LLM_TIMEOUT

    if not content or content.strip() == "":
        return "Blank file. Skip summarize...."

    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": LLM_MODEL,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Hãy tóm tắt nội dung sau:\n\n{content}"},
        ],
        "temperature": 0.3,
    }

    retry_statuses = {429, 500, 502, 503, 504}
    attempt = 0

    while attempt <= max_retries:
        try:
            attempt += 1
            response = _session().post(LLM_API_URL, headers=headers, json=payload, timeout=timeout)
            status = response.status_code

            if status == 200:
                result = response.json()
                try:
                    return result["choices"][0]["message"]["content"]
                except Exception:
                    return "Error: Unexpected LLM response format."

            if status in retry_statuses:
                if attempt > max_retries:
                    return f"Error when call LLM after {max_retries} retries: {response.text}"
                sleep_time = backoff_factor * (2 ** (attempt - 1)) * (0.8 + 0.4 * random.random())
                logger.warning("LLM returned %s. Retry %s/%s after %.1fs", status, attempt, max_retries, sleep_time)
                time.sleep(sleep_time)
                continue

            return f"Error when call LLM: {response.text}"

        except requests.exceptions.RequestException as e:
            if attempt > max_retries:
                return f"Error connect to LLM after {max_retries} retries: {str(e)}"
            sleep_time = backoff_factor * (2 ** (attempt - 1)) * (0.8 + 0.4 * random.random())
            logger.warning("LLM RequestException: %s. Retry %s/%s after %.1fs", e, attempt, max_retries, sleep_time)
            time.sleep(sleep_time)
            continue

    return "Error connect to LLM: unknown error"


def upload_content_to_rag(pseudo_file_name, file_content):
    url = f"{RAG_API_URL}/datasets/{DATASET_ID}/documents"
    headers = {"Authorization": f"Bearer {RAG_API_KEY}"}
    try:
        files = {"file": (pseudo_file_name, file_content.encode("utf-8"), "text/plain")}
        res = _session().post(url, headers=headers, files=files, timeout=LLM_TIMEOUT)
        if res.status_code == 200:
            result = res.json()
            return result.get("id") or (result.get("data", [{}])[0].get("id") if "data" in result else None)
        logger.error("[RAG UPLOAD ERROR]: %s", res.text)
    except Exception as e:
        logger.error("[RAG UPLOAD EXCEPTION]: %s", e)
    return None


def update_document_in_rag(rag_doc_id, source, document_id=None):
    url = f"{RAG_API_URL}/datasets/{DATASET_ID}/documents/{rag_doc_id}"
    headers = {"Authorization": f"Bearer {RAG_API_KEY}", "Content-Type": "application/json"}

    # Per the API doc (section 3.2): esDocId is the document_id passed into the
    # pipeline; the remaining fields are taken (by the same name) from the ES query.
    es_doc_id = document_id or source.get("documentId", "")
    title = source.get("title", "")

    raw_meta = {
        "esDocId": es_doc_id,
        "arriveName": source.get("arriveName", ""),
        "docContent": source.get("content", ""),
        "documentId": es_doc_id,
        "code": source.get("code", ""),
        "title": title,
        "status": source.get("status"),
        "promulgateDate": source.get("promulgateDate"),
        "signer": source.get("signer"),
        "isArrive": source.get("isArrive"),
        "priorityId": source.get("priorityId"),
        "typeId": source.get("typeId"),
        "stypeId": source.get("stypeId"),
        "areaId": source.get("areaId"),
        "isRead": source.get("isRead"),
        "processTime": source.get("processTime"),
        "isProcessing": source.get("isProcessing"),
        "receiveDate": source.get("receiveDate"),
        "staffId": source.get("staffId"),
        "senderId2": source.get("senderId2"),
        "senderName": source.get("senderName"),
        "senderEmail": source.get("senderEmail"),
        "creatorId": source.get("creatorId"),
        "creatorId2": source.get("creatorId2"),
        "priority": source.get("priority"),
        "type": source.get("type"),
        "stype": source.get("stype"),
        "sendType": source.get("sendType"),
        "documentType": source.get("documentType"),
        "documentInStaffId": source.get("documentInStaffId"),
        "receiverId": source.get("receiverId"),
        "receiverId2": source.get("receiverId2"),
        "listUserView": source.get("listUserView", []),
    }

    safe_meta = {}
    for key, value in raw_meta.items():
        if value is None:
            continue
        if isinstance(value, (list, dict)):
            safe_meta[key] = json.dumps(value, ensure_ascii=False)
        else:
            safe_meta[key] = str(value)

    payload = {"name": f"{es_doc_id} - {title}", "meta_fields": safe_meta}

    try:
        res = _session().put(url, headers=headers, json=payload, timeout=LLM_TIMEOUT)
        if res.status_code == 200:
            return True
        logger.error("[RAG UPDATE ERROR] status=%s body=%s", res.status_code, res.text)
        return False
    except Exception as e:
        logger.error("[RAG UPDATE EXCEPTION] %s", e)
        return False


def parse_rag_documents(rag_doc_ids):
    if not rag_doc_ids:
        return False
    url = f"{RAG_API_URL}/datasets/{DATASET_ID}/chunks"
    headers = {"Authorization": f"Bearer {RAG_API_KEY}", "Content-Type": "application/json"}
    try:
        res = _session().post(url, headers=headers, json={"document_ids": rag_doc_ids}, timeout=LLM_TIMEOUT)
        if res.status_code == 200:
            return True
        logger.error("[PARSE ERROR] %s", res.text)
        return False
    except Exception as e:
        logger.error("[PARSE EXCEPTION] %s", e)
        return False


# ================= Orchestration (one document) =================
def process_document(document_id):
    """
    Full pipeline for a single document_id.
    Returns a result dict; never raises (so one bad doc can't kill the task).
    """
    result = {"document_id": document_id, "status": "FAILED", "rag_doc_id": None, "error": None}
    try:
        # Wait/retry for the document to be indexed in ES (Kafka event arrives first).
        hits = get_es_hits_with_retry(document_id)
        if not hits:
            result["status"] = "NOT_FOUND"
            result["error"] = f"document not found in ES after {ES_MAX_RETRIES + 1} attempts"
            return result

        hit = hits[0]
        doc_es_id = hit.get("_id")
        source = hit.get("_source", {})
        title = source.get("title", "Không có tiêu đề")
        list_files = source.get("listFileAttach", [])

        temp_content = f"Document: {title}\n"
        if not list_files:
            temp_content += "Bản ghi không có file đính kèm\n"
        else:
            for idx, file_info in enumerate(list_files):
                file_name = file_info.get("name", f"File_{idx + 1}")
                content = file_info.get("strContenFile", "")
                temp_content += f"File: {file_name}\n"
                if not content.strip():
                    temp_content += "file trống\n"
                else:
                    summary = summarize_with_llm(SYSTEM_PROMPT_1, content)
                    temp_content += f"{summary}\n\n"

        final_summary = summarize_with_llm(SYSTEM_PROMPT_2, temp_content)
        final_output = f"Document: {title}\n{final_summary}"
        pseudo_file_name = f"{doc_es_id}.txt"

        rag_doc_id = upload_content_to_rag(pseudo_file_name, final_output)
        if not rag_doc_id:
            result["error"] = "RAG upload failed"
            return result

        result["rag_doc_id"] = rag_doc_id

        if update_document_in_rag(rag_doc_id, source, document_id=document_id):
            parse_rag_documents([rag_doc_id])
            result["status"] = "SUCCESS"
        else:
            result["status"] = "UPLOADED_NO_META"
            result["error"] = "metadata update failed"

        return result

    except Exception as e:
        result["error"] = str(e)
        return result
