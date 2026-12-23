"""list_namespaces on ValkeyStore / AsyncValkeyStore matches InMemoryStore."""

import pytest

pytest.importorskip("valkey")
pytest.importorskip("meteorjson")
fakeredis = pytest.importorskip("fakeredis")

from langgraph.store.base import MatchCondition  # noqa: E402
from langgraph.store.memory import InMemoryStore  # noqa: E402

from langgraph_checkpoint_aws import ValkeyStore  # noqa: E402
from langgraph_checkpoint_aws.store.valkey import AsyncValkeyStore  # noqa: E402
from langgraph_checkpoint_aws.store.valkey.base import (  # noqa: E402
    _list_namespaces_scan_pattern,
)

ITEMS = [
    (("users", "alice", "prefs"), "theme"),
    (("users", "alice", "notes"), "n1"),
    (("users", "bob", "prefs"), "theme"),
    (("usersettings", "global"), "x"),
    (("docs",), "readme"),
    (("a[1]", "x"), "k"),
    (("a1", "x"), "k"),
]

CASES = [
    pytest.param({}, id="all"),
    pytest.param({"prefix": ("users",)}, id="prefix-is-element-wise"),
    pytest.param({"prefix": ("user",)}, id="partial-element-no-match"),
    pytest.param({"prefix": ("users", "alice")}, id="two-element-prefix"),
    pytest.param({"suffix": ("prefs",)}, id="suffix"),
    pytest.param({"prefix": ("users",), "suffix": ("prefs",)}, id="prefix-and-suffix"),
    pytest.param({"max_depth": 2}, id="max-depth"),
    pytest.param({"prefix": ("users",), "max_depth": 2}, id="prefix-max-depth"),
    pytest.param({"prefix": ("users", "*", "prefs")}, id="wildcard"),
    pytest.param({"prefix": ("*", "alice")}, id="leading-wildcard"),
    pytest.param({"prefix": ("a[1]",)}, id="glob-chars-literal"),
    pytest.param({"prefix": ("users",), "limit": 1, "offset": 1}, id="pagination"),
]


@pytest.fixture(scope="module")
def reference() -> InMemoryStore:
    store = InMemoryStore()
    for namespace, key in ITEMS:
        store.put(namespace, key, {"v": 1})
    return store


@pytest.mark.parametrize("kwargs", CASES)
def test_sync_list_namespaces_matches_in_memory(reference, kwargs):
    store = ValkeyStore(fakeredis.FakeRedis())
    for namespace, key in ITEMS:
        store.put(namespace, key, {"v": 1})

    assert store.list_namespaces(**kwargs) == reference.list_namespaces(**kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("kwargs", CASES)
async def test_async_list_namespaces_matches_in_memory(reference, kwargs):
    store = AsyncValkeyStore(fakeredis.aioredis.FakeRedis())
    for namespace, key in ITEMS:
        await store.aput(namespace, key, {"v": 1})

    result = await store.alist_namespaces(**kwargs)
    assert result == reference.list_namespaces(**kwargs)


def test_scan_pattern_uses_literal_prefix_elements():
    def prefix(*path):
        return (MatchCondition(match_type="prefix", path=path),)

    assert _list_namespaces_scan_pattern(None) == "langgraph:*"
    assert _list_namespaces_scan_pattern(prefix("users")) == "langgraph:users/*"
    assert (
        _list_namespaces_scan_pattern(prefix("users", "*", "prefs"))
        == "langgraph:users/*"
    )
    assert _list_namespaces_scan_pattern(prefix("*", "alice")) == "langgraph:*"
    assert _list_namespaces_scan_pattern(prefix("a[1]?")) == r"langgraph:a\[1\]\?/*"
