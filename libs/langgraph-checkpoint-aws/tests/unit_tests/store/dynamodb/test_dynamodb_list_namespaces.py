"""list_namespaces on DynamoDBStore matches InMemoryStore."""

import os
from unittest.mock import Mock, patch

import pytest
from langgraph.store.memory import InMemoryStore

from langgraph_checkpoint_aws.store import DynamoDBStore

NAMESPACES = [
    ("users", "alice", "prefs"),
    ("users", "alice", "notes"),
    ("users", "bob", "prefs"),
    ("usersettings", "global"),
    ("docs",),
]

CASES = [
    pytest.param({}, id="all"),
    pytest.param({"prefix": ("users",)}, id="prefix"),
    pytest.param({"prefix": ("users", "*", "prefs")}, id="prefix-wildcard"),
    pytest.param({"prefix": ("*", "alice")}, id="leading-wildcard"),
    pytest.param({"suffix": ("prefs",)}, id="suffix"),
    pytest.param({"suffix": ("*", "prefs")}, id="suffix-wildcard"),
    pytest.param({"suffix": ("alice", "*")}, id="trailing-wildcard"),
    pytest.param({"prefix": ("users",), "suffix": ("prefs",)}, id="prefix-and-suffix"),
    pytest.param({"prefix": ("*",), "max_depth": 1}, id="wildcard-max-depth"),
]


@pytest.fixture(scope="module")
def reference() -> InMemoryStore:
    store = InMemoryStore()
    for namespace in NAMESPACES:
        store.put(namespace, "k", {"v": 1})
    return store


@pytest.fixture
def store() -> DynamoDBStore:
    client = Mock()
    client.get_waiter = Mock(return_value=Mock())
    client.scan.return_value = {
        "Items": [{"PK": {"S": ":".join(namespace)}} for namespace in NAMESPACES]
    }
    with patch(
        "langgraph_checkpoint_aws.store.dynamodb.base.create_dynamodb_client",
        return_value=client,
    ):
        with patch.dict(os.environ, {"AWS_DEFAULT_REGION": "us-east-1"}):
            return DynamoDBStore(table_name="test_table")


@pytest.mark.parametrize("kwargs", CASES)
def test_list_namespaces_matches_in_memory(store, reference, kwargs):
    assert store.list_namespaces(**kwargs) == reference.list_namespaces(**kwargs)
