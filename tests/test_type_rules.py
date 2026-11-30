import unittest

from scenario_compiler.type_rules import builtin_name, is_parameter_or_unknown, is_valid_builtin


class TypeRulesTest(unittest.TestCase):
    def test_double(self):
        for value in ("12.5", "-3", "+0.5e-3", ".5", "INF", "$EgoSpeed", "${$speed * 2}", "UNKNOWN"):
            self.assertTrue(is_valid_builtin(value, "Double"), value)
        for value in ("", "fast", "13.9 m/s", ".", "1e", "$"):
            self.assertFalse(is_valid_builtin(value, "Double"), value)

    def test_integer_ranges(self):
        self.assertTrue(is_valid_builtin("65535", "UnsignedShort"))
        self.assertFalse(is_valid_builtin("65536", "UnsignedShort"))
        self.assertFalse(is_valid_builtin("-1", "UnsignedInt"))
        self.assertTrue(is_valid_builtin("-2147483648", "Int"))
        self.assertFalse(is_valid_builtin("2147483648", "Int"))

    def test_boolean_and_datetime(self):
        self.assertTrue(is_valid_builtin("false", "Boolean"))
        self.assertFalse(is_valid_builtin("yes", "Boolean"))
        self.assertTrue(is_valid_builtin("2024-07-22T10:34:42.0Z", "DateTime"))
        self.assertTrue(is_valid_builtin("2024-07-22T10:34:42+01:00", "DateTime"))
        self.assertFalse(is_valid_builtin("22 Jul 2024", "DateTime"))
        self.assertFalse(is_valid_builtin("${1 + 1}", "DateTime"))

    def test_string_accepts_any_non_empty_text(self):
        self.assertTrue(is_valid_builtin("Verification team", "String"))
        self.assertFalse(is_valid_builtin("", "String"))

    def test_builtin_name(self):
        self.assertEqual(builtin_name("Double"), "Double")
        self.assertEqual(builtin_name("xsd:string"), "String")
        self.assertIsNone(builtin_name("VehicleCategory"))

    def test_parameter_or_unknown(self):
        self.assertTrue(is_parameter_or_unknown(" UNKNOWN "))
        self.assertTrue(is_parameter_or_unknown("$Ego_init_speed"))
        self.assertFalse(is_parameter_or_unknown("car"))


if __name__ == "__main__":
    unittest.main()
