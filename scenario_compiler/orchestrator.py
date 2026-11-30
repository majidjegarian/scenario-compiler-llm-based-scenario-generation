"""Scenario Interpretation Layer: schema-driven depth-first traversal (Text-to-Code).

Starting at the root element of the XSD, each construct (element, complexType,
simpleType, sequence, choice, all, group, attribute, simpleContent) has its own
handler. Decisions the schema leaves open are delegated to the LLM:

- optional or repeated elements: how many instances to create
- choices: which alternative to take
- optional attributes: whether to include them
- values: extracted from the scenario, or UNKNOWN when it does not say

Every answer is checked (range, option list, type pattern) and re-asked a
limited number of times. Only schema-defined names are ever offered to the
model, so the generated XML contains no out-of-schema tags.
"""

import logging
from dataclasses import dataclass, field

from .hints import HINTS_DIR, load_hint
from .protocol import append_log
from .schema_tree import SchemaIndex
from .type_rules import builtin_name, is_parameter_or_unknown, is_valid_builtin, type_hint
from .xml_writer import save_xml
from .xsd_parser import as_list, by_name, enumeration_values, parse_xsd_to_ordered_dict

log = logging.getLogger(__name__)

PARAMETER_PATTERN = "$[A-Za-z_][A-Za-z0-9_]*"

CATALOG_REFERENCE_HINT = """
Prefer CatalogReference only if a corresponding catalog file path is explicitly introduced in the Concrete Scenario.
If no catalog file path is known, introduced, or resolvable, do not use CatalogReference and instead choose the alternative option.
"""

EMPTY_ANSWER = (
    "The previous response was empty. Please extract the exact value from the provided text.\n"
    "- Respond only with the value.\n"
    "- If not found, respond only with 'UNKNOWN'.\n"
    "- Provide a single-line, direct answer with no explanations or alternatives."
)

SINGLE_ANSWER = "- Provide a single, direct answer with no explanations or alternative options."


@dataclass
class Occurrence:
    """Index of the instance being generated among its repeated siblings, plus the ones already done."""

    number: int = 1
    total: int = 1
    previous: list = field(default_factory=list)

    def header(self, name):
        text = (
            f"In the given scenario, it has been established that there are {self.total} <{name}> elements.\n\n"
            f"You are now processing for the {self.number}-th <{name}> element "
        )
        if self.number != 1:
            text += f"\nPreviously added <{name}> elements are:\n{self.previous}\n"
        return text


class _Trace:
    """Mirror tree of the visited elements, written to the interaction log for debugging."""

    def __init__(self, name, parent=None):
        self.name = name
        self.parent = parent
        self.children = []

    def child(self, name):
        node = _Trace(name, self)
        self.children.append(node)
        return node

    def render(self, depth=0):
        return "\n".join(["    " * depth + self.name] + [c.render(depth + 1) for c in self.children])


def _merge(target, part):
    """Merge a handler result (dict, nested lists of dicts, or None) into target."""
    if part is None:
        return
    if isinstance(part, list):
        for item in part:
            _merge(target, item)
    else:
        target.update(part)


class Orchestrator:
    """Generates the incomplete XML for one scenario.

    ask: callable prompt -> answer, e.g. an LLMClient connected to the LLM server.
    max_invalid: wrong-type answers before asking the model for its own best guess.
    max_retries: re-asks for structural questions before a safe default is used.
    """

    def __init__(self, xsd_path, ask, log_file=None, max_invalid=3, max_retries=10, hints_dir=HINTS_DIR):
        xsd = parse_xsd_to_ordered_dict(xsd_path)
        schema = xsd["xsd:schema"]
        self.root_elements = schema["xsd:element"]
        self.index = SchemaIndex(xsd)
        self._complex = by_name(schema.get("xsd:complexType"))
        self._simple = by_name(schema.get("xsd:simpleType"))
        self._groups = by_name(schema.get("xsd:group"))
        self.ask_llm = ask
        self.log_file = log_file
        self.max_invalid = max_invalid
        self.max_retries = max_retries
        self.hints_dir = hints_dir
        # Stack of open (element, filled attributes); also the recursion guard for choices.
        self.stack = [("ROOT", None)]
        self.last_pop = None
        self.trace = _Trace("Root")
        self._trace_at = self.trace

    def run(self, scenario_text=None):
        """Traverse the schema from its root and return the nested result for xml_writer."""
        if scenario_text is not None:
            self._log("Driving scenario:\n" + scenario_text + "\n")
        self._log("\nStart processing the whole XSD file:\n")
        result = self.process_element({"xsd:element": self.root_elements}, "OpenScenario", {})
        self._log("Traversed elements:\n" + self.trace.render())
        return result

    def generate(self, xml_path, scenario_text=None):
        result = self.run(scenario_text)
        save_xml(result, xml_path)
        log.info("incomplete XML written to %s", xml_path)
        return result

    # LLM interaction

    def _log(self, text):
        append_log(self.log_file, text)

    def _ask(self, prompt):
        self._log("USER_QUESTION:\n" + prompt)
        # Models often wrap single values in quotes or backticks.
        answer = (self.ask_llm(prompt) or "").strip().strip("`'\"").strip()
        self._log(f"\n\n->Assistant: {answer}\n\n")
        return answer

    def _ask_until(self, question, accept, correction, fallback, what, retries=None):
        """Ask, then re-ask with the question plus a correction until accept(answer) holds.

        The server is stateless, so every re-ask repeats the original question.
        """
        answer = self._ask(question)
        for _ in range(self.max_retries if retries is None else retries):
            if accept(answer):
                return answer
            answer = self._ask(question + "\n" + correction(answer))
        if accept(answer):
            return answer
        log.warning("no valid answer for %s, using %r", what, fallback)
        self._log(f"USER_INFO:\nno valid answer for {what}, using {fallback!r}")
        return fallback

    def _ask_value(self, question, type_name):
        """Ask for a built-in value; after max_invalid wrong answers ask for a best guess, then use UNKNOWN."""
        answer = self._ask_until(question, bool, lambda _: EMPTY_ANSWER, "UNKNOWN", "empty value")
        invalid = []
        while not is_valid_builtin(answer, type_name):
            invalid.append(answer)
            if len(invalid) > self.max_invalid:
                self._log(f"USER_INFO:\nno valid {type_name} value, using UNKNOWN")
                return "UNKNOWN"
            request = (
                "Please extract the correct value from the provided text.\n"
                if len(invalid) < self.max_invalid
                else "Please provide the best value based on your own knowledge and the history of the invalid values.\n"
            )
            previous = "\n".join(invalid)
            correction = (
                f"The previous responses including:\n({previous}) are invalid for type {type_name}. {request}"
                "- Provide a single, direct answer with no explanations or additional comments.\n"
                f"- The value {type_hint(type_name)}\n"
            )
            answer = self._ask(question + "\n" + correction)
        return answer

    def _element_hint(self, name):
        hint = load_hint("element", name, self.hints_dir)
        node = self.index.find(name)
        if node is not None and node.children:
            hint += f"\nHere are the possible elements of <{name}>\n{node.immediate_children()}\n"
        return "\n# HINT\nUse the following hint to guide your decision:\n" + hint if hint else ""

    def _stack_report(self):
        lines = []
        for depth, (name, attrs) in enumerate(self.stack):
            indent = "  " * (depth * 2)
            lines.append(indent + name)
            lines += [f"{indent}    {key} : {value}" for key, value in (attrs or {}).items()]
        return "\n".join(lines)

    # Handlers, one per XSD construct

    def process_element(self, elem_dict, parent_name, parent_attrs):
        """Apply minOccurs/maxOccurs: required singles are generated, everything else is counted by the LLM."""
        results = []
        for spec in as_list(elem_dict["xsd:element"]):
            name, type_name = spec["@name"], spec["@type"]
            min_occurs = int(spec.get("@minOccurs", 1))
            max_occurs = str(spec.get("@maxOccurs", "1"))
            if min_occurs == 1 and max_occurs == "1":
                self._log(
                    f"# STRUCTURE RULE\nExactly one <{name}> instance of type {type_name} "
                    f"is required and will be included for {parent_name}.\n"
                )
                results.append(self.generate_single_element(spec, Occurrence(), parent_attrs))
                continue
            count = self._ask_count(spec, parent_name, min_occurs, max_occurs)
            self._log(f"USER_INFO:\n{count} x <{name}>")
            if count == 0:
                continue
            values = []
            for i in range(count):
                result = self.generate_single_element(spec, Occurrence(i + 1, count, values), parent_attrs)
                if result and name in result:
                    values.append(result[name])
            results.append({name: values})
        return results

    def _ask_count(self, spec, parent_name, min_occurs, max_occurs):
        name = spec["@name"]
        question = (
            f"# QUESTION\n{parent_name} can contain, but is not required to contain, "
            f"an element <{name}> of type {spec['@type']}.\n"
            f"\nHow many <{name}> elements can you detect for {parent_name}?\n"
            f"- Minimum allowed: {min_occurs}\n"
            f"- Maximum allowed: {max_occurs}\n"
            "\n- Respond with a single integer value in the allowed range.\n"
            "- Do not include explanations, reasoning, or alternative answers.\n" + self._element_hint(name)
        )

        def in_range(answer):
            if not answer.isdigit():
                return False
            return int(answer) >= min_occurs and (max_occurs == "unbounded" or int(answer) <= int(max_occurs))

        def correction(answer):
            if not answer.isdigit():
                return f"Your previous respond as {answer} is invalid. Please enter a valid value.\n{SINGLE_ANSWER}"
            return (
                f"Invalid number. Minimum allowed: {min_occurs}, maximum allowed: {max_occurs}.\n"
                f"- Respond only with an integer value within this range.\n{SINGLE_ANSWER}"
            )

        return int(self._ask_until(question, in_range, correction, str(min_occurs), f"count of <{name}>"))

    def generate_single_element(self, spec, occurrence, parent_attrs):
        """Generate one instance of an element and return {name: content}."""
        if parent_attrs:
            self.stack[-1] = (self.stack[-1][0], parent_attrs)
        name, type_name = spec["@name"], spec["@type"]
        self.stack.append((name, None))
        self._trace_at = self._trace_at.child(name)
        self._log("USER_INFO:\nCurrent place in the elements hierarchy:\n" + self._stack_report() + "\n")

        builtin = builtin_name(type_name)
        if builtin:
            output = {name: self._ask_element_value(name, builtin, occurrence)}
        else:
            output = self.process_type(type_name, name, occurrence)

        self._log(f"USER_INFO:\noutput for <{name}> = {output}")
        self.last_pop = self.stack.pop()
        self._trace_at = self._trace_at.parent or self.trace
        return output

    def _ask_element_value(self, name, type_name, occurrence):
        question = (
            f"In the given scenario, it has been established that there are {occurrence.total} <{name}> elements.\n\n"
            f"What is the value of the {occurrence.number}-th <{name}> element based on the provided scenario text?\n"
        )
        if occurrence.number != 1:
            question += f"\nPreviously added <{name}> elements:\n{occurrence.previous}\n"
        question += (
            "\nInstructions:\n"
            "- Respond with a **single value only**.\n"
            "- Do **not** include any explanations or additional information.\n"
            f"- The value must follow the format: {type_hint(type_name)}\n"
        )
        return self._ask_value(question, type_name)

    def process_type(self, type_name, name, occurrence):
        if type_name in self._complex:
            return self.process_complex_type(self._complex[type_name], name, occurrence)
        if type_name in self._simple:
            return self.process_simple_type(self._simple[type_name])
        log.warning("type %s is not defined in the schema", type_name)
        return None

    def process_complex_type(self, body, name, occurrence):
        """Attributes first, then sequence, all, choice and simpleContent, as in the schema."""
        output, attrs = {}, {}
        if "xsd:attribute" in body:
            attrs = self.process_attribute(body["xsd:attribute"], name, occurrence)
            output.update(attrs)
        # Children see the parent's filled attributes, e.g. "Vehicle :{'name': 'Ego'}".
        label = f"{name} :{attrs}" if attrs else name
        if "xsd:sequence" in body:
            _merge(output, self.process_sequence(body["xsd:sequence"], label, attrs, occurrence))
        if "xsd:all" in body:
            _merge(output, self.process_all(body["xsd:all"], label, attrs))
        if "xsd:choice" in body:
            _merge(output, self.process_choice(body["xsd:choice"], label, attrs, occurrence))
        if "xsd:simpleContent" in body:
            _merge(output, self.process_simple_content(body["xsd:simpleContent"], name, occurrence))
        return {name: output}

    def process_sequence(self, sequence, parent_name, parent_attrs, occurrence):
        # xmltodict groups equal tags, so order is kept per tag kind; OpenSCENARIO never interleaves them.
        results = []
        for key, value in sequence.items():
            if key == "xsd:element":
                results += self.process_element({"xsd:element": value}, parent_name, parent_attrs)
            elif key == "xsd:group":
                results += [self.process_group(group, parent_name, occurrence) for group in as_list(value)]
        return results

    def process_all(self, all_block, parent_name, parent_attrs):
        output = {}
        for spec in as_list(all_block.get("xsd:element")):
            # Children of xsd:all default to minOccurs=1, as in XML Schema.
            element = {
                "@name": spec["@name"],
                "@type": spec["@type"],
                "@minOccurs": spec.get("@minOccurs", 1),
                "@maxOccurs": "1",
            }
            _merge(output, self.process_element({"xsd:element": element}, parent_name, parent_attrs))
        return output

    def process_choice(self, choice, parent_name, parent_attrs, occurrence):
        elements = as_list(choice.get("xsd:element"))
        groups = [g for g in as_list(choice.get("xsd:group")) if isinstance(g, dict) and "@ref" in g]
        # Recursion guard: never offer an element that is still open on the stack or was just closed.
        open_names = {name for name, _ in self.stack}
        last = self.last_pop[0] if self.last_pop else None
        options = [e["@name"] for e in elements if e["@name"] not in open_names and e["@name"] != last]
        group_names = [g["@ref"] for g in groups]
        if not options and not group_names:
            self._log(f"USER_INFO:\nno admissible choice for <{parent_name}>, branch skipped")
            return None

        question = (
            occurrence.header(parent_name)
            + f"The element <{parent_name}> should contain one of the following choices:\n"
            + "".join(f"\nElement: {name}" for name in options)
            + "".join(f"\nGroup: {name}" for name in group_names)
            + f"\n\nWhich one of them should be chosen to include for <{parent_name}> based on the given concrete scenario?\n"
            "- Only choose an item explicitly listed above.\n"
            "- Respond only with the exact option name.\n"
            "- Provide a single, direct answer with no explanations or alternatives.\n"
        )
        if "CatalogReference" in options:
            question += CATALOG_REFERENCE_HINT
        question += "".join(load_hint("group", name, self.hints_dir) for name in group_names)

        valid = options + group_names

        def correction(_):
            return (
                "Invalid option chosen. Give me a new answer. Select one of the following options based on the provided text:"
                f"\nElements: {', '.join(options) or 'None'}"
                f"\nGroups: {', '.join(group_names) or 'None'}"
                "\nEnter your choice: "
            )

        answer = self._ask_until(question, lambda a: a in valid, correction, valid[0], f"choice in <{parent_name}>")
        if answer in options:
            spec = dict(next(e for e in elements if e["@name"] == answer))
            spec["@minOccurs"] = 1  # a chosen alternative is always generated
            return self.process_element({"xsd:element": spec}, parent_name, parent_attrs)
        group = next(g for g in groups if g["@ref"] == answer)
        return self.process_group(group, parent_name, occurrence)

    def process_group(self, group, parent_name, occurrence):
        if "@name" not in group and "@ref" in group:
            target = self._groups.get(group["@ref"])
            return self.process_group(target, parent_name, occurrence) if target else None
        if "xsd:sequence" in group:
            return self.process_sequence(group["xsd:sequence"], parent_name, {}, occurrence)
        if "xsd:choice" in group:
            return self.process_choice(group["xsd:choice"], parent_name, {}, occurrence)
        return None

    def process_attribute(self, attributes, element_name, occurrence):
        """Ask for each required attribute; optional ones only if the LLM detects them in the scenario."""
        result = {}
        for attr in as_list(attributes):
            name, type_name = attr["@name"], attr.get("@type", "String")
            builtin = builtin_name(type_name)
            if attr.get("@use") != "required" and not self._include_optional(name, type_name, builtin, element_name):
                continue
            if builtin:
                result[name] = self._ask_attribute_value(name, builtin, element_name, occurrence)
            else:
                value = self.process_type(type_name, name, occurrence)
                result[name] = value.get(type_name, "UNKNOWN") if value else "UNKNOWN"
        return result

    def _include_optional(self, name, type_name, builtin, element_name):
        question = (
            f"The attribute '{name}' (type: '{type_name}') is optional.\n"
            f"Can you detect the attribute '{name}' (type: '{type_name}') for {element_name}? "
            "Reply with single letter: y for yes or n for no (without quotes).\n"
        )
        if builtin:
            question += f"# Hint\nThe expected value for this type {type_hint(builtin)}\n"
        question += "- Provide a single, direct answer with no explanations or alternative suggestions.\n"
        correction = (
            "Invalid input. Please enter only single letter: y for yes or n for no (without quotes).\n"
            f"Do not respond with 'UNKNOWN' to this specific question.\n{SINGLE_ANSWER}"
        )
        answer = self._ask_until(question, lambda a: a.lower() in ("y", "n"), lambda _: correction, "n", f"@{name}")
        return answer.lower() == "y"

    def _ask_attribute_value(self, name, type_name, element_name, occurrence):
        # Names are free identifiers, so the model invents one instead of leaving it UNKNOWN.
        if_missing = "a ONE-WORD REASONABLE NAME of your choice AND NOT UNKNOWN" if name == "name" else "UNKNOWN"
        question = (
            occurrence.header(element_name)
            + f"\nExtract the exact value of the attribute '{name}' of type '{type_name}' "
            f"for the element {self.stack[-1][0]} based on the provided text.\n"
            "- Respond only with the value.\n"
            f"- If not found, respond only with {if_missing}.\n"
            "- Provide a single-line, direct answer with no explanations or alternatives.\n"
            f"# Hint\nThe expected value for this type {type_hint(type_name)}\n"
        )
        return self._ask_value(question, type_name)

    def process_simple_content(self, simple_content, name, occurrence):
        # Only the attributes of the extension are generated; the text content stays empty.
        extension = simple_content.get("xsd:extension") or {}
        if "xsd:attribute" not in extension:
            return {}
        return self.process_attribute(extension["xsd:attribute"], name, occurrence)

    def process_simple_type(self, body):
        """Enumeration types: the answer must be one of the values, a $parameter, or UNKNOWN."""
        name = body.get("@name")
        values = enumeration_values(body)
        if not values:
            log.warning("simpleType %s has no enumeration; left as UNKNOWN", name)
            return {name: "UNKNOWN"}
        options = "".join(f"- {value}\n" for value in values)
        options += f"- Or provide a value matching the pattern: {PARAMETER_PATTERN}\n"
        question = (
            "Based on the provided text, please select exactly one of the following options:\n"
            "Please consider the case sensitivity in your answer.\n" + options + f"Enter the value for '{name}':"
        )

        def correction(answer):
            return (
                f"Your previous respond as {answer} is invalid. Please enter a valid value.\n"
                "- Provide a single, direct answer with no explanations or alternatives.\n"
                f"Extract the value for '{name}' based on the provided text.\n"
                "- Respond only with the exact value if it can be found.\n"
                "- Response should be one of the following items:\n"
                + options
                + "- Please consider the case sensitivity in your answer."
            )

        def accept(answer):
            return answer in values or is_parameter_or_unknown(answer)

        return {name: self._ask_until(question, accept, correction, "UNKNOWN", f"value of {name}", retries=5)}
