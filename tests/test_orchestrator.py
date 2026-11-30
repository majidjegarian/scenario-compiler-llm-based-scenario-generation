import os
import tempfile
import unittest
import xml.etree.ElementTree as ET

from scenario_compiler.metrics import schema_element_names
from scenario_compiler.orchestrator import Orchestrator
from scenario_compiler.xml_writer import to_xml
from tests.fakes import TOY_XSD, ScriptedLLM

try:
    import xmlschema
except ImportError:
    xmlschema = None


def generate(llm, xsd=TOY_XSD, **kwargs):
    orchestrator = Orchestrator(xsd, llm, **kwargs)
    text = to_xml(orchestrator.run())
    return text, ET.fromstring(text)


class OrchestratorTest(unittest.TestCase):
    def test_minimal_scenario(self):
        _, root = generate(ScriptedLLM())
        self.assertEqual(root.tag, "OpenSCENARIO")
        header = root.find("FileHeader")
        self.assertEqual(header.get("revMajor"), "1")
        self.assertIsNone(header.get("author"))
        self.assertIsNotNone(root.find("Entities"))
        self.assertIsNone(root.find("StopTrigger"))

    def test_repeated_elements_choice_and_enumeration(self):
        llm = ScriptedLLM(counts={"ScenarioObject": 2}, prefer=["Vehicle"], values={"maxSpeed": "33.3"})
        _, root = generate(llm)
        objects = root.findall("Entities/ScenarioObject")
        self.assertEqual(len(objects), 2)
        vehicle = objects[1].find("Vehicle")
        self.assertEqual(vehicle.get("vehicleCategory"), "car")
        self.assertEqual(vehicle.find("Performance").get("maxSpeed"), "33.3")
        # The second instance is generated with the first one as context.
        self.assertTrue(any("2-th <ScenarioObject>" in p and "Previously added" in p for p in llm.prompts))

    def test_only_schema_options_are_accepted(self):
        llm = ScriptedLLM(counts={"ScenarioObject": 1}, bad={"following choices": ["Truck", "Pedestrian"]})
        text, _ = generate(llm)
        names = schema_element_names(TOY_XSD)
        self.assertTrue(all(el.tag in names for el in ET.fromstring(text).iter()))
        retries = [p for p in llm.prompts if "Invalid option chosen" in p]
        self.assertEqual(len(retries), 2)
        # The server is stateless, so a re-ask repeats the question.
        self.assertTrue(all("should contain one of the following choices" in p for p in retries))

    def test_invalid_values_end_as_unknown(self):
        llm = ScriptedLLM(values={"revMajor": "one"})
        _, root = generate(llm, max_invalid=2)
        self.assertEqual(root.find("FileHeader").get("revMajor"), "UNKNOWN")
        self.assertEqual(sum("own knowledge" in p for p in llm.prompts), 1)

    def test_parameter_references_are_kept(self):
        llm = ScriptedLLM(counts={"ScenarioObject": 1}, prefer=["Vehicle"], values={"maxSpeed": "$EgoMaxSpeed"})
        _, root = generate(llm)
        self.assertEqual(root.find(".//Performance").get("maxSpeed"), "$EgoMaxSpeed")

    def test_out_of_range_count_falls_back_to_minimum(self):
        llm = ScriptedLLM(counts={"ScenarioObject": -1})
        _, root = generate(llm, max_retries=2)
        self.assertEqual(root.findall("Entities/ScenarioObject"), [])

    def test_recursion_guard(self):
        llm = ScriptedLLM(counts={"StopTrigger": 1}, prefer=["CompositeCondition"])
        _, root = generate(llm)
        self.assertEqual(len(root.findall(".//CompositeCondition")), 1)
        self.assertIsNotNone(root.find(".//CompositeCondition/SimulationTimeCondition"))

    def test_optional_attributes_and_simple_content(self):
        llm = ScriptedLLM(counts={"License": 1}, include_optional=True, values={"author": "WMG", "name": "MIT"})
        _, root = generate(llm)
        self.assertEqual(root.find("FileHeader").get("author"), "WMG")
        self.assertEqual(root.find("FileHeader/License").get("name"), "MIT")

    def test_interaction_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "run.log")
            Orchestrator(TOY_XSD, ScriptedLLM(), log_file=path).run("Ego drives at 20 m/s.")
            with open(path, encoding="utf-8") as f:
                text = f.read()
        self.assertIn("Ego drives at 20 m/s.", text)
        self.assertIn("USER_QUESTION:", text)
        self.assertIn("->Assistant: 1", text)

    @unittest.skipIf(xmlschema is None, "xmlschema not installed")
    def test_output_validates_against_schema(self):
        llm = ScriptedLLM(counts={"ScenarioObject": 2, "StopTrigger": 1, "License": 1}, include_optional=True)
        text, _ = generate(llm)
        xmlschema.XMLSchema(TOY_XSD).validate(text)

    @unittest.skipUnless(os.environ.get("OSC_XSD") and xmlschema, "set OSC_XSD to an OpenSCENARIO XSD")
    def test_output_validates_against_openscenario(self):
        xsd = os.environ["OSC_XSD"]
        counts = {name: 1 for name in schema_element_names(xsd)}
        text, _ = generate(ScriptedLLM(counts=counts, include_optional=True), xsd=xsd)
        xmlschema.XMLSchema(xsd).validate(text)


if __name__ == "__main__":
    unittest.main()
