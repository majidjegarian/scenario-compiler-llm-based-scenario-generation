"""Built-in OpenSCENARIO value types: lexical validation and prompt hints."""

import re

BUILTIN_TYPES = ("Boolean", "DateTime", "Double", "Int", "String", "UnsignedInt", "UnsignedShort")

# Plain XSD primitives, used directly by some schema versions (e.g. xsd:string in 1.0).
_XSD_PRIMITIVES = {
    "xsd:boolean": "Boolean",
    "xsd:dateTime": "DateTime",
    "xsd:double": "Double",
    "xsd:int": "Int",
    "xsd:string": "String",
    "xsd:unsignedInt": "UnsignedInt",
    "xsd:unsignedShort": "UnsignedShort",
}

# OpenSCENARIO allows parameter references ($name) and, for numbers and booleans, expressions (${...}).
PARAMETER = re.compile(r"\$[A-Za-z_][A-Za-z0-9_]*")
EXPRESSION = re.compile(r"\$\{[ A-Za-z0-9_+\-*/%$().,]*\}")

_PATTERNS = {
    "Boolean": r"true|false|1|0",
    "DateTime": r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})?",
    "Double": r"[-+]?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?|[-+]?INF|NaN",
    "Int": r"[-+]?\d+",
    "UnsignedInt": r"\+?\d+",
    "UnsignedShort": r"\+?\d+",
}

_RANGES = {
    "Int": (-(2**31), 2**31 - 1),
    "UnsignedInt": (0, 2**32 - 1),
    "UnsignedShort": (0, 2**16 - 1),
}

_HINTS = {
    "String": "must be a string",
    "Boolean": "must be one of the followings 'true', 'false', '1', '0'",
    "DateTime": f"should be in the following format: '{_PATTERNS['DateTime']}'",
    "Double": f"should be in the following format '{_PATTERNS['Double']}'",
    "Int": "should be an integer in the following format '[-+]?\\d+' between -2147483648 and 2147483647",
    "UnsignedInt": "should be an integer in the following format '\\d+' between 0 and 4294967295",
    "UnsignedShort": "should be an integer in the following format '\\d+' between 0 and 65535",
}


def builtin_name(type_name):
    """Return the canonical built-in type name, or None for schema-defined types."""
    if type_name in BUILTIN_TYPES:
        return type_name
    return _XSD_PRIMITIVES.get(type_name)


def type_hint(type_name):
    return _HINTS.get(type_name, "must be a string")


def is_parameter_or_unknown(value):
    value = value.strip()
    return value == "UNKNOWN" or PARAMETER.fullmatch(value) is not None


def is_valid_builtin(value, type_name):
    """Check a value against the lexical space of a built-in type. UNKNOWN is always accepted."""
    if not value:
        return False
    if value == "UNKNOWN" or type_name == "String" or PARAMETER.fullmatch(value):
        return True
    if type_name != "DateTime" and EXPRESSION.fullmatch(value):
        return True
    pattern = _PATTERNS.get(type_name)
    if pattern is None or not re.fullmatch(pattern, value):
        return False
    if type_name in _RANGES:
        low, high = _RANGES[type_name]
        return low <= int(value) <= high
    return True
