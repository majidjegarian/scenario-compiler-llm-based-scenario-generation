"""Schema Analysis Layer, step 1: read an XSD file into ordered dictionaries."""

from collections import OrderedDict

import xmltodict


def parse_xsd_to_ordered_dict(xsd_path):
    """Return the XSD as nested OrderedDicts that keep the declaration order."""
    with open(xsd_path, encoding="utf-8") as f:
        return xmltodict.parse(f.read(), dict_constructor=OrderedDict)


def as_list(value):
    """xmltodict returns one child as a dict and several as a list; always return a list."""
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def by_name(definitions):
    """Map @name -> definition for top-level complexTypes, simpleTypes or groups."""
    table = {}
    for definition in as_list(definitions):
        table.setdefault(definition.get("@name"), definition)
    return table


def enumeration_values(simple_type):
    """Enumeration values of a union simpleType such as VehicleCategory; [] if there are none."""
    union = simple_type.get("xsd:union")
    if not isinstance(union, dict):
        return []
    values = []
    for member in as_list(union.get("xsd:simpleType")):
        restriction = member.get("xsd:restriction") or {}
        values += [enum["@value"] for enum in as_list(restriction.get("xsd:enumeration"))]
    return values
