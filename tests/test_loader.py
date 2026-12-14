"""条文加载与校验测试（P2.9：先写，此时必须失败）。

数据是别人（B）录的，代码只能**在入口处把不合格的数据挡掉**。
不校验的后果不是报错，而是静默错答：``clause_id`` 重复会让引用校验
永远指向第一条，``source_url`` 缺失会让"出处展示"变成一句空话。

所以这里的每条断言都对应 ``data/schema.md`` 里的一条规则。

运行：

    python -m pytest tests/test_loader.py -q
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.loader import build_index, load_clauses  # noqa: E402


def _clause(clause_id: str, **overrides: Any) -> Dict[str, Any]:
    base = {
        "clause_id": clause_id,
        "law": "中华人民共和国劳动合同法",
        "article": "第十九条",
        "title": "试用期上限",
        "text": "劳动合同期限三个月以上不满一年的，试用期不得超过一个月。",
        "effective_date": "2008-01-01",
        "expired_date": None,
        "source_url": f"https://flk.npc.gov.cn/demo/{clause_id}",
        "tags": ["试用期"],
    }
    base.update(overrides)
    return base


def _write(tmp_path: Path, clauses: List[Dict[str, Any]], name: str = "labor_law.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(clauses, ensure_ascii=False), encoding="utf-8")
    return path


def test_loads_three_clauses(tmp_path: Path) -> None:
    path = _write(tmp_path, [_clause("LCL-19"), _clause("LCL-44"), _clause("LCL-10")])

    clauses = load_clauses(path)

    assert len(clauses) == 3
    assert [item["clause_id"] for item in clauses] == ["LCL-19", "LCL-44", "LCL-10"]
    # 数据字段原样保留，不要在这一层改名（source_url → source 是检索层的事）
    assert clauses[0]["source_url"].endswith("LCL-19")
    assert clauses[0]["tags"] == ["试用期"]


def test_build_index_from_three_clauses(tmp_path: Path) -> None:
    path = _write(tmp_path, [_clause("LCL-19"), _clause("LCL-44"), _clause("LCL-10")])

    index = build_index(load_clauses(path))

    assert "试用期" in index
    assert index["试用期"]["LCL-19"] >= 1
    # 倒排表里只应出现这 3 条的 id
    assert set(index["试用期"]) <= {"LCL-19", "LCL-44", "LCL-10"}


def test_missing_required_key_raises_value_error(tmp_path: Path) -> None:
    broken = _clause("LCL-19")
    del broken["source_url"]

    with pytest.raises(ValueError) as excinfo:
        load_clauses(_write(tmp_path, [broken]))

    assert "source_url" in str(excinfo.value)


def test_empty_field_raises_value_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        load_clauses(_write(tmp_path, [_clause("LCL-19", text="   ")]))


def test_duplicate_clause_id_raises_value_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError) as excinfo:
        load_clauses(_write(tmp_path, [_clause("LCL-19"), _clause("LCL-19")]))

    assert "clause_id" in str(excinfo.value)


def test_bad_effective_date_raises_value_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        load_clauses(_write(tmp_path, [_clause("LCL-19", effective_date="2008/01/01")]))


def test_tags_must_be_non_empty_list(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        load_clauses(_write(tmp_path, [_clause("LCL-19", tags="试用期")]))


def test_directory_loads_every_json_file(tmp_path: Path) -> None:
    """``data/`` 目录下允许多个 json（按法规分文件，换领域只加文件）。"""
    _write(tmp_path, [_clause("LCL-19")], name="labor_law.json")
    _write(tmp_path, [_clause("LCL-44")], name="labor_law_2.json")

    assert len(load_clauses(tmp_path)) == 2


def test_missing_directory_raises_file_not_found(tmp_path: Path) -> None:
    """知识库缺失要明确报错——P5 的「知识库缺失」友好提示靠这个异常。"""
    with pytest.raises(FileNotFoundError):
        load_clauses(tmp_path / "no_such_dir")


def test_not_a_list_raises_value_error(tmp_path: Path) -> None:
    path = tmp_path / "labor_law.json"
    path.write_text(json.dumps({"clauses": []}, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(ValueError):
        load_clauses(path)


def test_invalid_json_raises_value_error(tmp_path: Path) -> None:
    path = tmp_path / "labor_law.json"
    path.write_text("{ not json }", encoding="utf-8")

    with pytest.raises(ValueError):
        load_clauses(path)
