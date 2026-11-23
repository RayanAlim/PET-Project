"""Checks on the data-release definitions that don't need the raw DDXPlus files."""
import hashlib
import json

import pytest

from flexdp_data import prepare
from flexdp_data.render import TEMPLATES


def test_v2_templates_unchanged():
    # data/v2 was built from templates 0-3; changing them would silently change v2
    h = hashlib.sha256(json.dumps(TEMPLATES[:4]).encode()).hexdigest()
    assert h == V2_TEMPLATES_SHA256


@pytest.mark.parametrize("version", sorted(prepare.CONFIGS))
def test_owner_definitions_are_consistent(version):
    C = prepare.CONFIGS[version]
    owners = prepare.owner_map(C)  # raises if a pathology is given to two owners
    assert set(owners.values()) | {"gen"} == set(C["owners"])
    assert set(C["owner_templates"]) == set(C["owners"])
    used = [t for o in C["owners"] for t in C["owner_templates"][o]]
    assert len(used) == len(set(used)), "owners share a note template"
    assert all(0 <= t < len(TEMPLATES) for t in used)


def test_v3_owner_lists_disjoint():
    assert len(set(prepare.CARDIO_PATHOLOGIES)) == len(prepare.CARDIO_PATHOLOGIES) == 8
    assert set(prepare.CARDIO_PATHOLOGIES).isdisjoint(prepare.RESP_PATHOLOGIES)


def test_waterfill_cap():
    assert prepare.waterfill_cap([10, 100, 100], 110) == 50      # 10 + 50 + 50
    assert prepare.waterfill_cap([10, 100, 100], 1000) == 100    # everything fits
    assert prepare.waterfill_cap([5, 5], 3) == 1


def test_v2_config_frozen():
    C = prepare.CONFIGS["v2"]
    assert C["owners"] == ["resp", "gen"] and "split" not in C and "owner_pathologies" not in C


V2_TEMPLATES_SHA256 = "d5bdcefd535b7ee488fa1257028f36b763535d484516accf72d9afd5aae7ea51"
