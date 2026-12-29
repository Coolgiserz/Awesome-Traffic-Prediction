"""Bilingual README sections shared with the site's resource directory."""

from __future__ import annotations

import json
from pathlib import Path


def render_matrix(datasets: list[dict], zh: bool) -> str:
    headers = (
        ["数据集", "区域", "预测信号", "空间单元", "时间粒度", "示例步长", "指标", "切分"]
        if zh else
        ["Dataset", "Region", "Signal", "Spatial unit", "Interval", "Example horizons", "Metrics", "Split"]
    )
    signals = {"speed": ("Speed", "速度"), "demand_zone": ("Bike demand", "单车需求"),
               "demand_od": ("Taxi demand / OD", "出租车需求 / OD")}
    units = {"station": ("Stations or grid", "站点或网格"), "zone": ("Zones or grid", "分区或网格")}
    minute = " 分钟" if zh else " min"
    varies = "依论文而定" if zh else "Varies"
    rows = [headers, ["---"] * len(headers)]
    for d in datasets:
        if not d.get("local_doc"):
            continue
        nodes = str(d["nodes"]) if d.get("nodes") else units[d["spatial_unit"]][zh]
        interval = str(d["interval_minutes"]) + minute if d.get("interval_minutes") else varies
        split = ("按时间顺序" if zh else "Chronological") if d["split_policy"] == "chronological" else varies
        rows.append([
            f"[{d['name']}]({d['local_doc']})", d["region_zh" if zh else "region"],
            signals[d["signal_type"]][zh], nodes, interval,
            "/".join(map(str, d["common_horizons_minutes"])) + minute,
            ", ".join(d["metrics"]), split,
        ])
    return "".join("| " + " | ".join(row) + " |\n" for row in rows)


def render_resources(root: Path, lang: str) -> dict[str, str]:
    zh = lang == "zh"

    def read(file: str) -> list[dict]:
        return json.loads((root / file).read_text(encoding="utf-8"))

    def listing(records: list[dict]) -> str:
        lines = []
        for item in records:
            name = item.get("name_zh") if zh else None
            link = f"[{name or item['name']}]({item['url']})"
            if doc := item.get("local_doc"):
                link += f" · [{'使用说明' if zh else 'Guide'}]({doc})"
            note = item.get(f"description_{lang}")
            lines.append(f"- {link}" + (f" — {note}" if note else ""))
        return "\n".join(lines) + "\n"

    datasets = read("datasets.json")
    groups = read("research-groups.json")
    parts = []
    for china, heading in [(False, "中国以外地区" if zh else "Outside China"),
                           (True, "中国" if zh else "China")]:
        parts.append(f"#### {heading}\n\n" + listing([d for d in datasets if bool(d.get("in_china")) == china]))
    return {
        "DATASETS": "\n".join(parts),
        "TOOLKITS": listing(read("toolkits.json")),
        "COMPANIES": listing([g for g in groups if g["org_type"] == "company"]),
        "COLLEGES": listing([g for g in groups if g["org_type"] == "college"]),
        "BENCHMARK": render_matrix(datasets, zh),
    }
