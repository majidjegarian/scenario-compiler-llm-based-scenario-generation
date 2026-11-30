"""Element and group hints that are added to structure prompts (hints/<category>/<Name>.txt)."""

from pathlib import Path

HINTS_DIR = Path(__file__).parent / "hints"


def load_hint(category, name, hints_dir=HINTS_DIR):
    """Return the hint text for an XSD element or group, or an empty string."""
    path = Path(hints_dir) / category.removeprefix("xsd:") / f"{name}.txt"
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8").strip()
