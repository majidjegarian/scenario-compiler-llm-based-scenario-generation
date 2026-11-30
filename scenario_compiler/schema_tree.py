"""Schema Analysis Layer, steps 2 and 3: schema tree generator and XSD access layer.

The tree mirrors the element/attribute hierarchy of the XSD. Every keyword is
expanded only once; later occurrences are kept as leaves, which also stops
recursive type definitions. The index maps keywords to nodes so the
orchestrator can look up any element without walking the tree.
"""

import json

from anytree import AsciiStyle, NodeMixin, PreOrderIter, RenderTree

from .type_rules import BUILTIN_TYPES
from .xsd_parser import as_list, by_name, enumeration_values


class SchemaNode(NodeMixin):
    """One element, attribute or enumeration value in the schema tree."""

    def __init__(self, keyword, level, required, is_attribute=False, parent=None):
        self.keyword = keyword
        self.level = level
        self.required = required
        self.is_attribute = is_attribute
        self.parent = parent

    def __str__(self):
        # This text is part of LLM prompts; keep the format stable.
        label = f"{self.keyword} (Level: {self.level}, Required: {self.required})"
        return f"Attribute: {label}" if self.is_attribute else label

    def render(self):
        return "\n".join(f"{prefix}{node}" for prefix, _, node in RenderTree(self, style=AsciiStyle()))

    def immediate_children(self):
        if not self.children:
            return f"{self.keyword} has no children."
        return "\n".join(str(child) for child in self.children)

    def to_dict(self):
        return {
            "keyword": self.keyword,
            "level": self.level,
            "required": self.required,
            "children": [child.to_dict() for child in self.children],
        }


class SchemaTreeGenerator:
    """Builds a SchemaNode tree from the parsed XSD, starting at its root elements."""

    def __init__(self, xsd_dict, max_depth=75):
        schema = xsd_dict["xsd:schema"]
        self.max_depth = max_depth
        self.root = SchemaNode("ROOT", 0, False)
        self.max_seen_depth = 0
        self.seen = set()
        self._complex = by_name(schema.get("xsd:complexType"))
        self._simple = by_name(schema.get("xsd:simpleType"))
        self._groups = by_name(schema.get("xsd:group"))
        self._add_elements(as_list(schema.get("xsd:element")), self.root)

    def _new_node(self, keyword, parent, required, is_attribute=False):
        """Attach a node; return it only on the first occurrence of the keyword."""
        node = SchemaNode(keyword, parent.level + 1, required, is_attribute, parent=parent)
        if keyword in self.seen:
            return None
        self.seen.add(keyword)
        self.max_seen_depth = max(self.max_seen_depth, node.level)
        return node

    def _add_elements(self, specs, parent):
        for spec in specs:
            required = str(spec.get("@minOccurs", "1")) != "0"
            node = self._new_node(spec["@name"], parent, required)
            if node and spec["@type"] not in BUILTIN_TYPES and parent.level < self.max_depth:
                self._add_type(spec["@type"], node)

    def _add_attributes(self, attributes, parent):
        for attr in attributes:
            node = self._new_node(attr["@name"], parent, attr.get("@use") == "required", is_attribute=True)
            if node and attr.get("@type") not in BUILTIN_TYPES and node.level < self.max_depth:
                self._add_type(attr.get("@type"), node)

    def _add_type(self, type_name, node):
        if type_name in self._complex:
            self._add_complex(self._complex[type_name], node)
        elif type_name in self._simple:
            self._add_enumeration(self._simple[type_name], node)

    def _add_complex(self, body, node):
        if node.level + 1 >= self.max_depth:
            return
        if "xsd:sequence" in body:
            self._add_sequence(body["xsd:sequence"], node)
        if "xsd:all" in body:
            self._add_elements(as_list(body["xsd:all"].get("xsd:element")), node)
        if "xsd:choice" in body:
            self._add_choice(body["xsd:choice"], node)
        if "xsd:attribute" in body:
            self._add_attributes(as_list(body["xsd:attribute"]), node)

    def _add_sequence(self, sequence, node):
        for key, value in sequence.items():
            if key == "xsd:element":
                self._add_elements(as_list(value), node)
            elif key == "xsd:group":
                for group in as_list(value):
                    self._add_group(group, node)

    def _add_choice(self, choice, node):
        self._add_elements(as_list(choice.get("xsd:element")), node)
        for group in as_list(choice.get("xsd:group")):
            if "@ref" in group:
                self._add_group(group, node)

    def _add_group(self, group, node):
        if "@ref" in group:
            target = self._groups.get(group["@ref"])
            if target is not None:
                self._add_group(target, node)
        elif "xsd:sequence" in group:
            self._add_sequence(group["xsd:sequence"], node)
        elif "xsd:choice" in group:
            self._add_choice(group["xsd:choice"], node)

    def _add_enumeration(self, body, node):
        """Add the values of an enumeration type (e.g. VehicleCategory) as leaves."""
        for value in enumeration_values(body):
            SchemaNode(value, node.level + 1, False, parent=node)
            self.seen.add(value)
            self.max_seen_depth = max(self.max_seen_depth, node.level + 1)


class SchemaIndex:
    """XSD Access Layer: keyword -> node hash map for O(1) average lookup."""

    def __init__(self, xsd_dict, max_depth=75):
        generator = SchemaTreeGenerator(xsd_dict, max_depth)
        self.tree = generator.root
        self.depth = generator.max_seen_depth
        self.keywords = generator.seen
        self._index = {}
        for node in PreOrderIter(self.tree):
            known = self._index.get(node.keyword)
            # Prefer the expanded occurrence over repeated leaf copies.
            if known is None or (not known.children and node.children):
                self._index[node.keyword] = node

    def find(self, keyword):
        return self._index.get(keyword)

    def to_json(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.tree.to_dict(), f, indent=2)
