"""Checks on application JSON Schemas sent by a harness and on the answers returned for them."""
from .io import ProtocolError


def validate_application_schema(schema, response=None, *, check_response=False):
    from jsonschema import Draft202012Validator
    def no_refs(value):
        if isinstance(value,dict):
            if any(k in value for k in ("$ref", "$dynamicRef", "$recursiveRef")):
                raise ProtocolError("External/recursive schema resolution is not a released capability")
            for v in value.values():no_refs(v)
        elif isinstance(value,list):
            for v in value:no_refs(v)
    no_refs(schema)
    Draft202012Validator.check_schema(schema)
    if check_response:
        Draft202012Validator(schema).validate(response)
