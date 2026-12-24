# -*- coding: utf-8 -*-
"""AI 模型调用模块（第二阶段：AI 分析与建议展示）。

职责：
- 从项目根目录 .env 读取模型配置（只加载，不打印、不返回配置内容）。
- 读取 prompts/v1.txt 作为业务系统提示词。
- 通过 OpenAI 兼容接口（chat/completions）调用真实模型。
- 校验模型返回 JSON 的结构与数据有效性，过滤无法核实的条目。

安全约定：
- API Key 只在请求头中使用，任何日志、异常信息不包含密钥内容。
- 校验不通过的建议/问题直接过滤，不编造、不使用模拟数据。
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import httpx
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

# 启动时加载项目根目录的 .env（仅加载到进程环境变量，不输出内容）
load_dotenv(BASE_DIR / ".env")

# 单次分析的数据量上限（避免超出模型上下文；超出时提示缩减数据）
MAX_ANALYZE_TASKS = 200
MAX_ANALYZE_CHATS = 500

REQUEST_TIMEOUT = 120.0  # 模型调用超时（秒）

# 支持的业务提示词版本（用于对照实验；键为版本号，值为提示词文件相对路径）
PROMPT_VERSIONS = {"v1": "prompts/v1.txt", "v2": "prompts/v2.txt"}


class AIConfigError(Exception):
    """AI 配置缺失或不完整。"""


class AICallError(Exception):
    """模型调用失败或返回内容无法解析。"""


# ------------------ 配置与提示词 ------------------

def get_config() -> Tuple[str, str, str, Optional[str]]:
    """读取 AI 配置；缺失时抛出 AIConfigError，不泄露具体值。"""
    base_url = (os.getenv("AI_BASE_URL") or "").strip().rstrip("/")
    model = (os.getenv("AI_MODEL") or "").strip()
    api_key = (os.getenv("AIHUBMIX_API_KEY") or "").strip()
    proxy = (os.getenv("AI_PROXY") or "").strip() or None
    if not base_url or not model or not api_key:
        raise AIConfigError(
            "AI 配置不完整：请在项目根目录 .env 中填写 AI_BASE_URL、AI_MODEL、"
            "AIHUBMIX_API_KEY 后重启服务。"
        )
    return base_url, model, api_key, proxy


def load_system_prompt(prompt_version: str = "v1") -> str:
    """读取指定版本的业务提示词文件（仅支持 v1 / v2）。"""
    filename = PROMPT_VERSIONS.get(prompt_version)
    if filename is None:
        raise AIConfigError(
            "不支持的提示词版本：{}，仅允许 v1 和 v2。".format(prompt_version)
        )
    prompt_path = BASE_DIR / filename
    if not prompt_path.is_file():
        raise AIConfigError("未找到业务提示词文件 {}。".format(filename))
    text = prompt_path.read_text(encoding="utf-8").strip()
    if not text:
        raise AIConfigError("业务提示词文件 {} 为空。".format(filename))
    return text


# ------------------ 模型调用 ------------------

def _extract_json(text: str) -> Dict[str, Any]:
    """从模型返回文本中提取 JSON 对象（兼容 ```json 围栏与多余说明文字）。"""
    content = text.strip()
    if content.startswith("```"):
        first_newline = content.find("\n")
        if first_newline != -1:
            content = content[first_newline + 1:]
        if content.rstrip().endswith("```"):
            content = content.rstrip()[:-3]
        content = content.strip()
    start = content.find("{")
    end = content.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise AICallError("模型返回内容中未找到 JSON 对象，请重试。")
    try:
        parsed = json.loads(content[start:end + 1])
    except json.JSONDecodeError:
        raise AICallError("模型返回内容不是合法 JSON，请重试。")
    if not isinstance(parsed, dict):
        raise AICallError("模型返回的 JSON 不是对象结构，请重试。")
    return parsed


def call_model(
    tasks: List[dict], chats: List[dict], prompt_version: str = "v1"
) -> Dict[str, Any]:
    """调用模型进行业务分析。

    tasks / chats 为已解析的行数据列表；所有异常均转为带中文说明的
    AIConfigError / AICallError，且不包含密钥等敏感信息。

    返回字典：
    - prompt_version：本次实际使用的提示词版本
    - model：本次使用的模型名称
    - raw_content：模型原始输出文本（用于实验记录）
    - parsed：解析后的 JSON 对象
    """
    base_url, model, api_key, proxy = get_config()
    system_prompt = load_system_prompt(prompt_version)

    user_content = json.dumps({"tasks": tasks, "chats": chats}, ensure_ascii=False)
    request_body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.1,
    }
    headers = {
        "Authorization": "Bearer " + api_key,
        "Content-Type": "application/json",
    }

    client_kwargs: Dict[str, Any] = {"timeout": REQUEST_TIMEOUT}
    if proxy:
        client_kwargs["proxy"] = proxy

    try:
        with httpx.Client(**client_kwargs) as client:
            response = client.post(
                base_url + "/chat/completions", headers=headers, json=request_body
            )
            response.raise_for_status()
            data = response.json()
    except httpx.TimeoutException:
        raise AICallError("连接 AI 模型超时，请稍后重试。")
    except httpx.HTTPStatusError as exc:
        # 只提示状态码，不输出请求头与响应体，避免泄露敏感信息
        raise AICallError(
            "AI 模型服务返回错误（HTTP {}），请稍后重试。".format(exc.response.status_code)
        )
    except httpx.RequestError:
        raise AICallError("无法连接 AI 模型服务，请检查网络或 AI_PROXY 代理设置。")
    except ValueError:
        raise AICallError("AI 模型服务返回了无法解析的内容，请重试。")

    choices = data.get("choices") if isinstance(data, dict) else None
    if not isinstance(choices, list) or not choices:
        raise AICallError("AI 模型服务返回格式异常，请重试。")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise AICallError("AI 模型返回内容为空，请重试。")

    return {
        "prompt_version": prompt_version,
        "model": model,
        "raw_content": content,
        "parsed": _extract_json(content),
    }


# ------------------ 结果校验 ------------------

def validate_analysis(
    result: Dict[str, Any],
    tasks: List[dict],
    chats: List[dict],
    task_fields: List[str],
) -> Dict[str, Any]:
    """校验模型返回的分析结果，只保留能与真实数据对上的条目。

    校验规则：
    - suggestions 必须包含 task_id / field / old_value / new_value / reason /
      evidence_ids，且 task_id、field、old_value（与任务表当前值一致）、
      evidence_ids（必须存在于聊天记录且非空）全部能对上，否则过滤。
    - questions 必须包含 question 与 evidence_ids；task_id 可为 null，
      非空时必须存在于任务表；evidence_ids 中出现的编号必须存在。
    - 被过滤条目只计数，不展示、不修改、不编造。
    """
    raw_suggestions = result.get("suggestions")
    raw_questions = result.get("questions")
    if not isinstance(raw_suggestions, list) or not isinstance(raw_questions, list):
        raise AICallError("模型返回的 JSON 缺少 suggestions 或 questions 数组，请重试。")

    # 依据真实上传数据建立索引
    task_index: Dict[str, dict] = {}
    for row in tasks:
        task_id = str(row.get("编号", "")).strip()
        if task_id:
            task_index[task_id] = row
    chat_id_set: Set[str] = set()
    for row in chats:
        chat_id = str(row.get("编号", "")).strip()
        if chat_id:
            chat_id_set.add(chat_id)
    field_set: Set[str] = set(task_fields)

    def normalize_evidence(raw_ids: Any) -> Optional[List[str]]:
        """证据编号必须全部是已存在的聊天编号；合法返回标准化列表，否则 None。"""
        if not isinstance(raw_ids, list):
            return None
        normalized: List[str] = []
        for item in raw_ids:
            if item is None or isinstance(item, bool):
                return None
            text = str(item).strip()
            if not text or text not in chat_id_set:
                return None
            normalized.append(text)
        return normalized

    valid_suggestions: List[dict] = []
    invalid_suggestions = 0
    for item in raw_suggestions:
        kept = False
        if isinstance(item, dict):
            task_id = item.get("task_id")
            field = item.get("field")
            evidence = normalize_evidence(item.get("evidence_ids"))
            if (
                isinstance(task_id, str)
                and task_id.strip() in task_index
                and isinstance(field, str)
                and field.strip() in field_set
                and evidence  # 修改建议必须有依据
            ):
                task_id = task_id.strip()
                field = field.strip()
                actual_value = str(task_index[task_id].get(field, "")).strip()
                old_value = item.get("old_value")
                new_value = item.get("new_value")
                reason = item.get("reason")
                if (
                    isinstance(old_value, str)
                    and old_value.strip() == actual_value
                    and isinstance(new_value, str)
                    and isinstance(reason, str)
                    and reason.strip()
                ):
                    valid_suggestions.append({
                        "task_id": task_id,
                        "field": field,
                        "old_value": old_value,
                        "new_value": new_value,
                        "reason": reason.strip(),
                        "evidence_ids": evidence,
                    })
                    kept = True
        if not kept:
            invalid_suggestions += 1

    valid_questions: List[dict] = []
    invalid_questions = 0
    for item in raw_questions:
        kept = False
        if isinstance(item, dict):
            task_id = item.get("task_id")
            question = item.get("question")
            evidence = normalize_evidence(item.get("evidence_ids"))
            task_ok = (
                task_id is None
                or (isinstance(task_id, str) and task_id.strip() in task_index)
            )
            if (
                task_ok
                and isinstance(question, str)
                and question.strip()
                and evidence is not None
            ):
                normalized_task_id = (
                    task_id.strip()
                    if isinstance(task_id, str) and task_id.strip()
                    else None
                )
                valid_questions.append({
                    "task_id": normalized_task_id,
                    "question": question.strip(),
                    "evidence_ids": evidence,
                })
                kept = True
        if not kept:
            invalid_questions += 1

    return {
        "suggestions": valid_suggestions,
        "questions": valid_questions,
        "filtered_suggestions": invalid_suggestions,
        "filtered_questions": invalid_questions,
    }
