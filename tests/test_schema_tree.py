import unittest

from scenario_compiler.schema_tree import SchemaIndex
from scenario_compiler.xsd_parser import parse_xsd_to_ordered_dict
from tests.fakes import TOY_XSD


class SchemaTreeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = SchemaIndex(parse_xsd_to_ordered_dict(TOY_XSD))

    def children(self, keyword):
        return [child.keyword for child in self.index.find(keyword).children]

    def test_required_flags(self):
        self.assertTrue(self.index.find("OpenSCENARIO").required)
        self.assertFalse(self.index.find("StopTrigger").required)
        self.assertTrue(self.index.find("revMajor").required)
        self.assertFalse(self.index.find("author").required)

    def test_groups_and_choices_are_resolved(self):
        self.assertEqual(self.children("OpenSCENARIO"), ["FileHeader", "Entities", "StopTrigger"])
        self.assertEqual(self.children("ScenarioObject"), ["CatalogReference", "Vehicle", "name"])

    def test_elements_come_before_attributes(self):
        self.assertEqual(self.children("FileHeader"), ["License", "author", "description", "revMajor"])

    def test_enumeration_values_are_leaves(self):
        self.assertEqual(self.children("vehicleCategory"), ["car", "truck"])

    def test_recursive_type_is_expanded_once(self):
        self.assertEqual(self.children("CompositeCondition"), ["CompositeCondition", "SimulationTimeCondition"])

    def test_index_prefers_the_expanded_node(self):
        # SimulationTimeCondition also appears later as an unexpanded leaf.
        self.assertEqual(self.children("SimulationTimeCondition"), ["value"])

    def test_prompt_text_format(self):
        text = self.index.find("Performance").immediate_children()
        self.assertEqual(text, "Attribute: maxSpeed (Level: 6, Required: True)")
        self.assertEqual(
            self.index.find("CatalogReference").immediate_children(),
            "Attribute: catalogName (Level: 5, Required: True)",
        )


if __name__ == "__main__":
    unittest.main()
