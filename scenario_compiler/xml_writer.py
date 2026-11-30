"""Serialize the orchestrator's nested dict/list result to pretty-printed XML.

Mapping: a dict whose values are all scalars becomes an element with attributes,
a nested dict becomes child elements, a list becomes repeated elements, and a
scalar inside a dict becomes an attribute of the parent.
"""

import xml.dom.minidom
import xml.etree.ElementTree as ET


def _is_scalar(value):
    return isinstance(value, (str, int, float, bool))


def _build(parent, data):
    if isinstance(data, dict):
        for key, value in data.items():
            if value is None:
                continue
            if isinstance(value, dict):
                child = ET.SubElement(parent, key)
                if all(_is_scalar(v) or v is None for v in value.values()):
                    for attr, attr_value in value.items():
                        if attr_value is not None:
                            child.set(attr, str(attr_value))
                else:
                    _build(child, value)
            elif isinstance(value, list):
                for item in value:
                    _build(ET.SubElement(parent, key), item)
            else:
                parent.set(key, str(value))
    elif isinstance(data, list):
        for item in data:
            _build(ET.SubElement(parent, parent.tag), item)
    elif data is not None:
        parent.text = str(data)


def to_xml(result):
    """Return pretty XML for a result of the form [{"OpenSCENARIO": {...}}]."""
    root_dict = result[0] if isinstance(result, list) else result
    root_tag, content = next(iter(root_dict.items()))
    root = ET.Element(root_tag)
    _build(root, content)
    return xml.dom.minidom.parseString(ET.tostring(root, encoding="unicode")).toprettyxml(indent="   ")


def save_xml(result, path):
    text = to_xml(result)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return text
