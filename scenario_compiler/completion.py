"""Finalization Layer: Code Completion of the incomplete XML.

Strategies:
- fill (default): replace every UNKNOWN attribute value with a single value
  inferred from the scenario and the lines already completed.
- vet: revisit every attribute value and correct it against the scenario;
  values the scenario does not support become UNKNOWN.
- vet+fill: vet, then fill on its output.
- global: send the whole file once and let the model edit values in place.

The line-by-line modes pass all previously processed lines as context, change
only the value under revision and never add or remove tags.
"""

import difflib
import logging
import re
from xml.sax.saxutils import escape

log = logging.getLogger(__name__)

STRATEGIES = ("fill", "vet", "vet+fill", "global")

ATTRIBUTE = re.compile(r'(\w+)="([^"]*)"')
UNKNOWN_ATTRIBUTE = re.compile(r'(\w+)="(UNKNOWN)"')

_LINE_EDITOR = """
You are a strict XML line-by-line editor for OpenSCENARIO files.

You will be given:
- A textual concrete driving scenario.
- Previous correct XML lines.
- The last line of XML to revise.
"""

VET_SYSTEM = (
    _LINE_EDITOR
    + """
Your task is to update only the last line based on the scenario and prior context.

Rules:
1. If any attribute or text value is "UNKNOWN":
   - Replace it with the most precise, contextually accurate single-word value strictly based on the scenario.
   - If no suitable value exists in the scenario, leave it as "UNKNOWN".
2. If values are not "UNKNOWN":
   - Verify if they fit the scenario.
   - Correct if wrong, otherwise leave unchanged.
3. Do not modify any other lines or add/remove XML tags or attributes.
4. Output **no explanations**, **no extra text**, **only the new value**.

Concrete scenario:
{scenario}
"""
)

FILL_SYSTEM = (
    _LINE_EDITOR
    + """
Your task is to replace the "UNKNOWN"s of the last line based on your own knowledge considering the previous correct lines.

Rules:
1. If any attribute or text value is "UNKNOWN" it means that it was not mentioned explicitly in the concrete scenario:
   - Replace "UNKNOWN" with the most precise, contextually accurate single-word value of your own to match the semantics of the concrete driving scenario.
2. Never answer with more than one word.
3. Do not modify any other lines or add/remove XML tags or attributes.
4. Output **no explanations**, **no extra text**, **only the new value**.

Concrete scenario:
{scenario}
"""
)

VET_INSTRUCTIONS = (
    "- Reply with exactly one word.\n"
    "- If no precise replacement exists in the scenario, reply with UNKNOWN.\n"
    "- Do not output anything else (no explanations, no punctuation).\n"
)

FILL_INSTRUCTIONS = (
    '- Replace "UNKNOWN" with the most precise, contextually accurate single-word value of your own '
    "to match the semantics of the concrete driving scenario.\n"
    "- Do not output anything else (no explanations, no punctuation).\n"
)

GLOBAL_SYSTEM = """
You are a **strict XML editing assistant** working with OpenSCENARIO files.

Your task:
ONLY fill in missing attribute values (UNKNOWN) or missing text content inside already existing elements.
You MAY modify attribute values only if the change is unambiguously required by the scenario description.

Absolutely forbidden:
- Adding new XML elements, attributes, or tags
- Removing any existing XML element or attribute
- Changing XML structure, hierarchy, or tag order

Mandatory:
- For every line you modify or complete, insert a single-line XML comment (<!-- ... -->) immediately above the changed line, summarizing what you changed.
- Leave any part of the XML unchanged if there is not enough information to confidently fill or fix it.
- Respect and preserve the original indentation and formatting.
- If you are uncertain, leave the value as UNKNOWN. Do not guess.

Output format:
=== xml ===
<Raw updated XML here, with only allowed inline edits and comments>
=== end of xml ===

Do not give any extra description outside the output format lines.
"""


def ollama_chat(model, temperature=None):
    """Return (system, user) -> answer for a local Ollama model."""
    import ollama

    options = {"temperature": temperature} if temperature is not None else None

    def chat(system, user):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return ollama.chat(model=model, messages=messages, options=options).message.content

    return chat


def _clean(answer):
    """One line, no surrounding quotes, and safe inside an XML attribute."""
    answer = " ".join((answer or "").split()).strip("`'\" ")
    return escape(answer, {'"': "&quot;"})


def _one_word(chat, system, question, retries=2):
    """Re-ask until the answer is one word; join leftover words with underscores."""
    answer = _clean(chat(system, question))
    for _ in range(retries):
        if answer and len(answer.split()) == 1:
            return answer
        answer = _clean(
            chat(
                system,
                question + f"- Your previous answer was: {answer or '(empty)'}\n"
                "- That answer is many words where it should be exactly one word.\n"
                "- Reply with exactly one word.\n"
                "- If your answer consists of multiple words combined into a single concept, "
                'connect them using underscores ("_") to respect the one-word output rule.\n',
            )
        )
    return "_".join(answer.split()) or "UNKNOWN"


def _check_header(lines):
    # Structural check before any edit.
    if len(lines) < 2 or not lines[0].strip().startswith("<?xml") or lines[1].strip() != "<OpenSCENARIO>":
        raise ValueError("expected an XML declaration followed by <OpenSCENARIO>")


def _edit_line_by_line(xml, chat, system, pattern, describe, instructions):
    lines = xml.splitlines()
    _check_header(lines)
    done = [lines[0].strip(), lines[1].strip()]
    edits = 0
    for line in lines[2:]:
        for key, value in pattern.findall(line):
            context = "\n".join(done)
            question = (
                f"\nGiven the previous XML lines:\n{context}\nAnd the last XML line:\n{line}\n"
                f"\nDetermine the best replacement for {describe(key, value)}.\nInstructions:\n\n{instructions}"
            )
            answer = _one_word(chat, system, question)
            if answer != value:
                edits += 1
            line = line.replace(f'{key}="{value}"', f'{key}="{answer}"', 1)
        done.append(line.rstrip())
    log.info("%d values changed", edits)
    return "\n".join(done) + "\n"


def vet_values(scenario, xml, chat):
    """Strategy A: check every attribute value against the scenario."""
    return _edit_line_by_line(
        xml,
        chat,
        VET_SYSTEM.format(scenario=scenario),
        ATTRIBUTE,
        lambda key, value: f'{key} currently set to "{value}"',
        VET_INSTRUCTIONS,
    )


def fill_unknowns(scenario, xml, chat):
    """Strategy B: replace only UNKNOWN placeholders."""
    return _edit_line_by_line(
        xml,
        chat,
        FILL_SYSTEM.format(scenario=scenario),
        UNKNOWN_ATTRIBUTE,
        lambda key, _: f"{key} currently not set",
        FILL_INSTRUCTIONS,
    )


def complete_global(scenario, xml, chat):
    """One-pass completion of the whole file; suited to files that are mostly complete."""
    user = (
        f"=== Concrete Scenario Description ===\n{scenario}\n=== End of Scenario ===\n\n"
        f"=== Incomplete OpenSCENARIO XML ===\n{xml}\n=== End of XML ===\n"
    )
    response = chat(GLOBAL_SYSTEM, user)
    markers = ("=== xml ===", "=== end of xml ===")
    return "\n".join(line for line in response.splitlines() if line.strip().lower() not in markers) + "\n"


def complete(scenario, xml, chat, strategy="fill"):
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}, expected one of {STRATEGIES}")
    if strategy == "global":
        return complete_global(scenario, xml, chat)
    if strategy in ("vet", "vet+fill"):
        xml = vet_values(scenario, xml, chat)
    if strategy in ("fill", "vet+fill"):
        xml = fill_unknowns(scenario, xml, chat)
    return xml


def unified_diff(old, new, old_name="incomplete", new_name="completed"):
    return "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), old_name, new_name))
