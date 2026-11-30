import re
import unittest

from scenario_compiler.completion import complete

INCOMPLETE = """<?xml version="1.0" ?>
<OpenSCENARIO>
   <FileHeader author="WMG" revMajor="1"/>
   <Performance maxSpeed="UNKNOWN" maxAcceleration="10.0"/>
   <Center x="UNKNOWN" y="0.0" z="UNKNOWN"/>
</OpenSCENARIO>
"""


class FakeChat:
    """Answers by attribute name; answers can be a list to script retries."""

    def __init__(self, answers):
        self.answers = {key: list(value) if isinstance(value, list) else [value] for key, value in answers.items()}
        self.calls = []

    def __call__(self, system, user):
        self.calls.append((system, user))
        key = re.search(r"replacement for (\w+)", user).group(1)
        options = self.answers.get(key, ["UNKNOWN"])
        return options.pop(0) if len(options) > 1 else options[0]


class CompletionTest(unittest.TestCase):
    def test_fill_replaces_only_unknown_values(self):
        chat = FakeChat({"maxSpeed": "69.44", "x": "1.4", "z": "0.8"})
        result = complete("Ego, max speed 69.44 m/s.", INCOMPLETE, chat, "fill")
        self.assertIn('maxSpeed="69.44" maxAcceleration="10.0"', result)
        self.assertIn('<Center x="1.4" y="0.0" z="0.8"/>', result)
        self.assertNotIn("UNKNOWN", result)
        self.assertEqual(len(chat.calls), 3)
        # Previously completed lines are part of the context.
        self.assertIn('maxSpeed="69.44"', chat.calls[1][1])

    def test_answers_are_cleaned(self):
        chat = FakeChat({"maxSpeed": ['"69.44"'], "x": ["about 1.4 m", "1.4 m", "one point four"], "z": "\n0.8\n"})
        result = complete("", INCOMPLETE, chat, "fill")
        self.assertIn('maxSpeed="69.44"', result)
        self.assertIn('x="one_point_four"', result)
        self.assertIn('z="0.8"', result)

    def test_empty_answer_keeps_unknown(self):
        result = complete("", INCOMPLETE, FakeChat({"maxSpeed": ""}), "fill")
        self.assertIn('maxSpeed="UNKNOWN"', result)

    def test_vet_then_fill(self):
        chat = FakeChat({"author": "UNKNOWN", "revMajor": "1", "maxSpeed": "UNKNOWN", "maxAcceleration": "10.0"})
        result = complete("", INCOMPLETE, chat, "vet")
        self.assertIn('author="UNKNOWN"', result)
        vet_calls = len(chat.calls)
        self.assertEqual(vet_calls, 7)

        chat = FakeChat({"author": ["UNKNOWN", "Team"], "maxSpeed": ["UNKNOWN", "50"]})
        result = complete("", INCOMPLETE, chat, "vet+fill")
        self.assertIn('author="Team"', result)
        self.assertIn('maxSpeed="50"', result)

    def test_global(self):
        body = INCOMPLETE.replace('maxSpeed="UNKNOWN"', 'maxSpeed="20"')
        result = complete("", INCOMPLETE, lambda system, user: f"=== xml ===\n{body}=== end of xml ===", "global")
        self.assertNotIn("===", result)
        self.assertIn('maxSpeed="20"', result)

    def test_rejects_unexpected_input(self):
        with self.assertRaises(ValueError):
            complete("", "<OpenSCENARIO/>", FakeChat({}), "fill")
        with self.assertRaises(ValueError):
            complete("", INCOMPLETE, FakeChat({}), "rewrite")


if __name__ == "__main__":
    unittest.main()
