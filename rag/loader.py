"""条文数据加载与校验。

职责单一：**把 ``data/*.json`` 变成「可信的条文列表」，不合格的数据在入口就挡掉。**

为什么校验放在加载器而不是数据录入端：录数据的是人（B），会漏字段、会复制粘贴
出重复 ``clause_id``。不校验的后果不是报错，是静默错答——重复 id 会让引用校验
永远指向第一条，缺 ``source_url`` 会让"出处展示"变成一句空话。

字段定义见 ``data/schema.md``；本文件的校验规则必须与那份文档逐条对应。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from rag.index import build_index, tokenize  # noqa: F401  (build_index 在此重导出)

# 默认知识库目录：项目根 / data
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# 必填字段（与 data/schema.md 的字段表一致）
REQUIRED_FIELDS = (
    "clause_id",
    "law",
    "article",
    "title",
    "text",
    "effective_date",
    "source_url",
    "tags",
)

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

Clause = Dict[str, Any]


def load_clauses(path: Optional[Union[str, Path]] = None) -> List[Clause]:
    """读条文数据：传目录读其中所有 ``*.json``，传文件只读该文件，留空读 ``data/``。

    返回校验过的条文列表（原样保留字段，不改名——``source_url`` → ``source``
    是检索层的事）。
    """
    files = _resolve_files(path)
    clauses: List[Clause] = []
    for file in files:
        clauses.extend(_read_json(file))
    return validate_clauses(clauses)


def _resolve_files(path: Optional[Union[str, Path]]) -> List[Path]:
    target = Path(path) if path is not None else DEFAULT_DATA_DIR
    if target.is_dir():
        files = sorted(target.glob("*.json"))
        if not files:
            raise FileNotFoundError(
                f"知识库目录 {target} 里没有 *.json 条文数据。"
                "请先按 data/schema.md 录入，或检查 DATA_DIR 配置。"
            )
        return files
    if target.is_file():
        return [target]
    raise FileNotFoundError(
        f"找不到知识库路径 {target}。检查 data/ 目录是否存在，或 DATA_DIR 是否指错。"
    )


def _read_json(file: Path) -> List[Clause]:
    try:
        raw = file.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"读不了条文文件 {file.name}：{exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{file.name} 不是合法 JSON：{exc}") from exc
    if not isinstance(data, list):
        raise ValueError(
            f"{file.name} 的顶层必须是条文数组 []，实际是 {type(data).__name__}。"
            "（不要用 {\"clauses\": [...]} 包一层）"
        )
    return data


def validate_clauses(clauses: List[Clause]) -> List[Clause]:
    """逐条校验：字段齐、值非空、日期格式、tags 是非空列表、``clause_id`` 不重复。"""
    seen: Dict[str, int] = {}
    for position, clause in enumerate(clauses, start=1):
        if not isinstance(clause, dict):
            raise ValueError(f"第 {position} 条不是对象（JSON object），实际是 {type(clause).__name__}")

        clause_id = str(clause.get("clause_id") or "").strip()
        label = clause_id or f"第 {position} 条"

        missing = [field for field in REQUIRED_FIELDS if field not in clause]
        if missing:
            raise ValueError(
                f"{label} 缺少字段：{'、'.join(missing)}（字段定义见 data/schema.md）"
            )

        for field in REQUIRED_FIELDS:
            if field == "tags":
                continue
            value = clause.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{label} 的 {field} 必须是非空字符串，实际是 {value!r}")

        if not _DATE_RE.match(clause["effective_date"]):
            raise ValueError(
                f"{label} 的 effective_date 必须是 YYYY-MM-DD，实际是 {clause['effective_date']!r}"
            )

        expired_date = clause.get("expired_date")
        if expired_date is not None and not (
            isinstance(expired_date, str) and _DATE_RE.match(expired_date)
        ):
            raise ValueError(
                f"{label} 的 expired_date 只能是 null 或 YYYY-MM-DD，实际是 {expired_date!r}"
            )

        tags = clause.get("tags")
        if not isinstance(tags, list) or not tags:
            raise ValueError(f"{label} 的 tags 必须是非空数组，实际是 {tags!r}")
        if any(not isinstance(tag, str) or not tag.strip() for tag in tags):
            raise ValueError(f"{label} 的 tags 里有空值或非字符串：{tags!r}")

        if clause_id in seen:
            raise ValueError(
                f"clause_id 重复：{clause_id}（第 {seen[clause_id]} 条与第 {position} 条）"
                "。编号是引用校验的白名单，不允许重号。"
            )
        seen[clause_id] = position

    return clauses


__all__ = [
    "DEFAULT_DATA_DIR",
    "REQUIRED_FIELDS",
    "build_index",
    "load_clauses",
    "validate_clauses",
]
