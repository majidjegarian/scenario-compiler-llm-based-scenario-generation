"""Structural metrics for generated OpenSCENARIO files, as used in the paper's comparison.

tags           opening, closing and self-closing element tags
values         attribute assignments key="value"
unknown        values still set to UNKNOWN
out_of_schema  tags whose name is not an element declared in the XSD

Tags are found with a regular expression rather than an XML parser, so files
from baseline LLMs that are not well-formed can still be scored.
"""

import re
import xml.etree.ElementTree as ET
from pathlib import Path

TAG = re.compile(r"<\s*(/?)\s*([A-Za-z_][\w.\-:]*)([^<>]*?)/?\s*>")
VALUE = re.compile(r'[\w:.\-]+\s*=\s*"[^"]*"')
COMMENT = re.compile(r"<!--.*?-->", re.S)
XSD_NS = "{http://www.w3.org/2001/XMLSchema}"


def schema_element_names(xsd_path):
    root = ET.parse(xsd_path).getroot()
    return {el.get("name") for el in root.iter(f"{XSD_NS}element") if el.get("name")}


def xml_stats(text, valid_names=None):
    text = COMMENT.sub("", text)
    tags = values = out_of_schema = 0
    for match in TAG.finditer(text):
        closing, name, body = match.groups()
        tags += 1
        if valid_names is not None and name not in valid_names:
            out_of_schema += 1
        if not closing:
            values += len(VALUE.findall(body))
    unknown = len(re.findall(r'="UNKNOWN"', text))
    return {"tags": tags, "values": values, "unknown": unknown, "out_of_schema": out_of_schema}


def summarize(paths, xsd_path=None):
    """Per-file stats plus the per-file average, with filled and out-of-schema percentages."""
    names = schema_element_names(xsd_path) if xsd_path else None
    rows = []
    for path in paths:
        stats = xml_stats(Path(path).read_text(encoding="utf-8", errors="replace"), names)
        stats["filled_pct"] = 100.0 * (stats["values"] - stats["unknown"]) / stats["values"] if stats["values"] else 0.0
        stats["out_of_schema_pct"] = 100.0 * stats["out_of_schema"] / stats["tags"] if stats["tags"] else 0.0
        rows.append((str(path), stats))
    average = {}
    if rows:
        for key in rows[0][1]:
            average[key] = sum(stats[key] for _, stats in rows) / len(rows)
    return rows, average


def format_table(rows, average, with_schema):
    columns = ["tags", "values", "unknown", "filled_pct"] + (
        ["out_of_schema", "out_of_schema_pct"] if with_schema else []
    )
    width = max([len("average")] + [len(Path(path).name) for path, _ in rows])
    lines = ["file".ljust(width) + "".join(f"{c:>19}" for c in columns)]
    for path, stats in rows + [("average", average)]:
        cells = (f"{stats[c]:>19.1f}" if isinstance(stats[c], float) else f"{stats[c]:>19}" for c in columns)
        lines.append(Path(path).name.ljust(width) + "".join(cells))
    return "\n".join(lines)
