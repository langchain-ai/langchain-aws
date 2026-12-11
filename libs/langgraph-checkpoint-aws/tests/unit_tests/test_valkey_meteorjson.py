"""Regression tests for the Valkey saver and store's move from orjson to meteorjson.

orjson 3.10.6 through 3.13.0 has an unpatched key-cache flaw in ``loads``: a crafted
object key can collide with a previously parsed key and come back as that key instead
(https://blog.trailofbits.com/2026/12/10/unpatched-critical-vulnerabilities-in-orjson/).
The Valkey code must parse with meteorjson, the patched fork, not orjson.
"""

import re
from pathlib import Path

import pytest

pytest.importorskip("meteorjson")

import langgraph_checkpoint_aws
from langgraph_checkpoint_aws.checkpoint.valkey.base import BaseValkeySaver
from langgraph_checkpoint_aws.store.valkey.document_utils import DocumentProcessor

# The example from the Trail of Bits post: under orjson, parsing this after
# {"admin": false} returns {"admin": True}.
SEED = b'{"admin":false}'
COLLIDING_KEY = "group:tkim2bobgfja6gmln7n"

_ORJSON_IMPORT = re.compile(r"^\s*(import orjson\b(?! as)|from orjson\b)", re.MULTILINE)


def test_package_does_not_import_orjson_directly() -> None:
    package_dir = Path(langgraph_checkpoint_aws.__file__).parent
    offenders = [
        str(path.relative_to(package_dir))
        for path in package_dir.rglob("*.py")
        if _ORJSON_IMPORT.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []


def test_store_value_keeps_colliding_key() -> None:
    DocumentProcessor.parse_document_value({"value": SEED})
    parsed = DocumentProcessor.parse_document_value(
        {"value": f'{{"{COLLIDING_KEY}":true}}'.encode()}
    )
    assert parsed == {COLLIDING_KEY: True}


def test_checkpoint_writes_keep_colliding_key() -> None:
    BaseValkeySaver._parse_writes_blob(b'[{"admin":false}]')
    parsed = BaseValkeySaver._parse_writes_blob(
        f'[{{"{COLLIDING_KEY}":true}}]'.encode()
    )
    assert parsed == [{COLLIDING_KEY: True}]
