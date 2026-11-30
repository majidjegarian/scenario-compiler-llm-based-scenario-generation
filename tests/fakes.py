"""Scripted stand-ins for the LLM, so the tests need no model or server."""

import re
from pathlib import Path

TOY_XSD = str(Path(__file__).parent / "data" / "toy_schema.xsd")

DEFAULT_VALUES = {
    "Double": "12.5",
    "Int": "1",
    "UnsignedInt": "1",
    "UnsignedShort": "1",
    "Boolean": "true",
    "DateTime": "2024-07-22T10:34:42Z",
    "String": "Ego",
}


class ScriptedLLM:
    """Answers orchestrator prompts by simple rules.

    counts:   element name -> number of instances (default: the minimum)
    prefer:   options to pick in a choice when offered (default: the first option)
    values:   attribute name -> answer (default: a valid value for its type)
    bad:      prompt substring -> wrong answers returned before the rules apply
    """

    def __init__(self, counts=None, prefer=(), include_optional=False, values=None, bad=None):
        self.counts = counts or {}
        self.prefer = list(prefer)
        self.include_optional = include_optional
        self.values = values or {}
        self.bad = {key: list(answers) for key, answers in (bad or {}).items()}
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        for key, answers in self.bad.items():
            if key in prompt and answers:
                return answers.pop(0)
        if "Reply with single letter" in prompt:
            return "y" if self.include_optional else "n"
        match = re.search(r"How many <(\w+)> elements.*?Minimum allowed: (\d+)", prompt, re.S)
        if match:
            return str(self.counts.get(match.group(1), int(match.group(2))))
        if "should contain one of the following choices" in prompt:
            options = re.findall(r"\n(?:Element|Group): (\w+)", prompt)
            return next((p for p in self.prefer if p in options), options[0])
        if "select exactly one of the following options" in prompt:
            return re.search(r"\n- (\w+)\n", prompt).group(1)
        match = re.search(r"attribute '(\w+)' of type '(\w+)'", prompt)
        if match:
            return self.values.get(match.group(1), DEFAULT_VALUES.get(match.group(2), "UNKNOWN"))
        return "UNKNOWN"
