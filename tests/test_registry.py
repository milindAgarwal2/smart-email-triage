"""Tests for triage/registry.py: picking a taxonomy by tenant_id."""

from pathlib import Path

import pytest
import yaml

from triage.registry import UnknownTenantError, load_registry
from triage.taxonomy import TaxonomyError

REPO_TAXONOMIES = Path(__file__).resolve().parents[1] / "taxonomies"


def write_taxonomy(folder: Path, filename: str, tenant_id: str, categories: list[str]) -> None:
    data = {
        "tenant_id": tenant_id,
        "version": 1,
        "business": f"Business {tenant_id}",
        "fallback": {
            "id": "needs_human",
            "label": "Needs Human Review",
            "route": {"assign_to": "reviewer", "sla_minutes": 60},
        },
        "categories": [
            {
                "id": cid,
                "label": cid.title(),
                "description": f"Emails about {cid} for {tenant_id}.",
                "risk": "normal",
                "route": {"assign_to": "office", "sla_minutes": 60},
            }
            for cid in categories
        ],
    }
    (folder / filename).write_text(yaml.safe_dump(data))


@pytest.fixture
def two_tenants(tmp_path: Path) -> Path:
    write_taxonomy(tmp_path, "hvac.yaml", "hvac_demo", ["emergency", "repair"])
    write_taxonomy(tmp_path, "dental.yaml", "smile_dental", ["toothache", "appointment"])
    return tmp_path


# --- Picking the right taxonomy ----------------------------------------------


def test_picks_taxonomy_by_tenant_id(two_tenants):
    registry = load_registry(two_tenants)
    assert registry.get("hvac_demo").category_ids == ["emergency", "repair"]
    assert registry.get("smile_dental").category_ids == ["toothache", "appointment"]


def test_unknown_tenant_raises(two_tenants):
    registry = load_registry(two_tenants)
    with pytest.raises(UnknownTenantError, match="joes_plumbing"):
        registry.get("joes_plumbing")


def test_lists_tenants(two_tenants):
    registry = load_registry(two_tenants)
    assert registry.tenant_ids == ["hvac_demo", "smile_dental"]
    assert "hvac_demo" in registry
    assert len(registry) == 2


def test_tenant_comes_from_file_content_not_filename(tmp_path):
    write_taxonomy(tmp_path, "whatever_name.yaml", "acme_hvac", ["emergency", "repair"])
    registry = load_registry(tmp_path)
    assert registry.tenant_ids == ["acme_hvac"]


def test_yml_extension_is_also_loaded(tmp_path):
    write_taxonomy(tmp_path, "shop.yml", "shop", ["orders", "returns"])
    assert load_registry(tmp_path).tenant_ids == ["shop"]


def test_repo_taxonomies_folder_loads():
    assert "hvac_demo" in load_registry(REPO_TAXONOMIES)


# --- Folder comes from config ------------------------------------------------


def test_folder_from_env(two_tenants, monkeypatch):
    monkeypatch.setenv("TAXONOMY_DIR", str(two_tenants))
    assert len(load_registry()) == 2


# --- Errors fail at startup, not on a live email -------------------------------


def test_duplicate_tenant_id_across_files(tmp_path):
    write_taxonomy(tmp_path, "a.yaml", "hvac_demo", ["emergency", "repair"])
    write_taxonomy(tmp_path, "b.yaml", "hvac_demo", ["billing", "repair"])
    with pytest.raises(TaxonomyError, match="duplicate tenant_id 'hvac_demo'") as exc:
        load_registry(tmp_path)
    assert "a.yaml" in str(exc.value) and "b.yaml" in str(exc.value)


def test_one_broken_file_fails_the_whole_load(two_tenants):
    (two_tenants / "broken.yaml").write_text("tenant_id: broken\ncategories: []\n")
    with pytest.raises(TaxonomyError, match="broken.yaml"):
        load_registry(two_tenants)


def test_all_broken_files_are_reported_together(two_tenants):
    (two_tenants / "broken1.yaml").write_text("tenant_id: one\n")
    (two_tenants / "broken2.yaml").write_text("tenant_id: two\n")
    with pytest.raises(TaxonomyError) as exc:
        load_registry(two_tenants)
    assert "broken1.yaml" in str(exc.value) and "broken2.yaml" in str(exc.value)


def test_missing_folder(tmp_path):
    with pytest.raises(TaxonomyError, match="not found"):
        load_registry(tmp_path / "nope")


def test_empty_folder(tmp_path):
    with pytest.raises(TaxonomyError, match="no taxonomy files"):
        load_registry(tmp_path)
