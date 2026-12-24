# -*- coding: utf-8 -*-
"""聊天记录辅助任务更新工具 —— 第二阶段：CSV 上传预览 + AI 分析建议。

本地服务提供：任务表 / 聊天记录 CSV 上传解析与预览、调用 AI 模型
生成任务更新建议与待确认问题（详见 ai.py 与 prompts/v1.txt）。
不使用数据库；暂不做人工确认、任务回写与导出。

启动方法：
    python -m uvicorn main:app --reload --port 8000
    或直接运行：python main.py
然后浏览器访问 http://127.0.0.1:8000
"""

import csv
import io
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import ai
from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="聊天记录辅助任务更新工具",
    description="第二阶段：CSV 上传预览 + AI 分析建议（本地运行，无数据库）",
    version="0.2.0",
)

# ------------------ 字段与限制 ------------------

TASK_REQUIRED_FIELDS = ["编号", "工作项", "责任人", "当前安排", "截止日", "验收条件"]
CHAT_REQUIRED_FIELDS = ["编号", "时间", "来源", "内容"]

MAX_FILE_SIZE = 10 * 1024 * 1024  # 单个文件上限：10MB
MAX_PREVIEW_ROWS = 10000          # 预览行数上限，超出部分截断并提示

# 解码顺序：utf-8-sig 会自动去掉 BOM，同时兼容普通 UTF-8；
# gb18030 用于兼容部分 Windows/Excel 导出的中文 CSV。
DECODE_ENCODINGS = ("utf-8-sig", "utf-8", "gb18030")


# ------------------ CSV 解析 ------------------

def decode_text(content: bytes) -> str:
    """按常见编码依次尝试解码，优先 UTF-8（自动处理 BOM）。"""
    for encoding in DECODE_ENCODINGS:
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(
        "文件编码无法识别，请将 CSV 另存为 UTF-8（推荐，可带 BOM）或 GB18030 编码后重新上传。"
    )


def parse_csv(
    content: bytes, required_fields: List[str], label: str
) -> Tuple[List[str], List[dict], str]:
    """解析 CSV 字节内容，返回 (表头字段, 数据行, 截断提示)。

    只校验表头是否包含必需字段；数据单元格保留原始内容，不做改写。
    """
    text = decode_text(content)
    if not text.strip():
        raise ValueError("{}：CSV 文件内容为空，请检查文件后重新上传。".format(label))

    rows = list(csv.reader(io.StringIO(text)))

    # 定位表头行（跳过文件开头的空行）
    header: List[str] = []
    found_header = False
    body_rows: List[List[str]] = []
    for row in rows:
        if not found_header:
            if any(cell.strip() for cell in row):
                header = [cell.strip() for cell in row]
                found_header = True
            continue
        body_rows.append(row)

    if not found_header:
        raise ValueError("{}：CSV 文件内容为空，请检查文件后重新上传。".format(label))

    missing = [field for field in required_fields if field not in header]
    if missing:
        raise ValueError(
            "{}：表头字段不符合要求，缺少「{}」。需要的字段为：{}，请核对 CSV 首行列名。".format(
                label, "、".join(missing), "、".join(required_fields)
            )
        )

    data: List[dict] = []
    non_empty_total = 0
    for row in body_rows:
        if not any(cell.strip() for cell in row):
            continue  # 跳过空行
        non_empty_total += 1
        if len(data) >= MAX_PREVIEW_ROWS:
            continue
        record = {}
        for index, field in enumerate(header):
            record[field] = row[index] if index < len(row) else ""
        data.append(record)

    warning = ""
    if non_empty_total > MAX_PREVIEW_ROWS:
        warning = "数据量较大，当前仅预览前 {} 行（共 {} 行）。".format(
            MAX_PREVIEW_ROWS, non_empty_total
        )

    return header, data, warning


# ------------------ 接口 ------------------

async def read_upload(file: UploadFile, label: str) -> bytes:
    """读取上传文件并做基础校验：扩展名、非空、大小限制。"""
    filename = file.filename or ""
    if not filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="{}：请上传 .csv 格式的文件，当前文件为「{}」。".format(
                label, filename or "未命名"
            ),
        )
    content = await file.read()
    if not content:
        raise HTTPException(
            status_code=400, detail="{}：文件内容为空，请检查后重新上传。".format(label)
        )
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail="{}：文件超过 {}MB 限制，请拆分后重新上传。".format(
                label, MAX_FILE_SIZE // (1024 * 1024)
            ),
        )
    return content


@app.post("/api/upload/tasks")
async def upload_tasks(file: UploadFile = File(..., description="任务表 CSV 文件")):
    """上传任务表：编号、工作项、责任人、当前安排、截止日、验收条件。"""
    content = await read_upload(file, "任务表")
    try:
        header, data, warning = parse_csv(content, TASK_REQUIRED_FIELDS, "任务表")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"count": len(data), "fields": header, "rows": data, "warning": warning}


@app.post("/api/upload/chats")
async def upload_chats(file: UploadFile = File(..., description="聊天记录 CSV 文件")):
    """上传聊天记录：编号、时间、来源、内容。"""
    content = await read_upload(file, "聊天记录")
    try:
        header, data, warning = parse_csv(content, CHAT_REQUIRED_FIELDS, "聊天记录")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"count": len(data), "fields": header, "rows": data, "warning": warning}


@app.post("/api/analyze")
async def analyze(payload: Dict[str, Any] = Body(...)):
    """调用 AI 模型分析任务表与聊天记录，返回校验后的建议与问题。

    请求体：{"tasks": [任务行...], "chats": [聊天行...],
             "prompt_version": "v1" 或 "v2"，缺省为 "v1"}
    响应体：{"suggestions": [...], "questions": [...],
             "filtered_suggestions": n, "filtered_questions": n,
             "prompt_version": "本次实际使用的提示词版本",
             "record": {实验记录：提示词版本、模型、输入数据、
                        模型原始输出、校验后结果、分析时间}}
    """
    tasks = payload.get("tasks") if isinstance(payload, dict) else None
    chats = payload.get("chats") if isinstance(payload, dict) else None
    if (
        not isinstance(tasks, list) or not tasks
        or not isinstance(chats, list) or not chats
    ):
        raise HTTPException(
            status_code=400,
            detail="请先上传任务表和聊天记录（两份有效数据齐全后才能分析）。",
        )
    if not all(isinstance(row, dict) for row in tasks) or not all(
        isinstance(row, dict) for row in chats
    ):
        raise HTTPException(
            status_code=400, detail="数据格式不正确，请重新上传任务表和聊天记录。"
        )
    if len(tasks) > ai.MAX_ANALYZE_TASKS or len(chats) > ai.MAX_ANALYZE_CHATS:
        raise HTTPException(
            status_code=400,
            detail="数据量超出单次分析上限（任务最多 {} 行、聊天最多 {} 行），请缩减后重试。".format(
                ai.MAX_ANALYZE_TASKS, ai.MAX_ANALYZE_CHATS
            ),
        )

    # 提示词版本：仅允许 v1 / v2，缺省为 v1
    prompt_version = payload.get("prompt_version") or "v1"
    if prompt_version not in ai.PROMPT_VERSIONS:
        raise HTTPException(
            status_code=400, detail="不支持的提示词版本，仅允许 v1 和 v2。"
        )

    analysis_started = datetime.now()
    try:
        call_result = ai.call_model(tasks, chats, prompt_version)
    except ai.AIConfigError as exc:
        # 配置类错误：不包含任何密钥内容
        raise HTTPException(status_code=500, detail=str(exc))
    except ai.AICallError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    # 以真实上传数据为准校验 AI 结果，无法核实的条目被过滤
    task_fields = [str(field) for field in tasks[0].keys()]
    validated = ai.validate_analysis(call_result["parsed"], tasks, chats, task_fields)

    # 实验记录：保存版本、模型、输入输出与分析时间；不含任何密钥或请求头
    record = {
        "record_version": 1,
        "analysis_time": analysis_started.strftime("%Y-%m-%d %H:%M:%S"),
        "prompt_version": call_result["prompt_version"],
        "model": call_result["model"],
        "input": {
            "task_count": len(tasks),
            "chat_count": len(chats),
            "tasks": tasks,
            "chats": chats,
        },
        "model_raw_output": call_result["raw_content"],
        "validated_result": {
            "suggestions": validated["suggestions"],
            "questions": validated["questions"],
            "filtered_suggestions": validated["filtered_suggestions"],
            "filtered_questions": validated["filtered_questions"],
        },
    }

    return {
        "suggestions": validated["suggestions"],
        "questions": validated["questions"],
        "filtered_suggestions": validated["filtered_suggestions"],
        "filtered_questions": validated["filtered_questions"],
        "prompt_version": call_result["prompt_version"],
        "record": record,
    }


@app.get("/", include_in_schema=False)
async def index():
    """返回前端页面。"""
    return FileResponse(BASE_DIR / "index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
