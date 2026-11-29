"""Pick the right taxonomy for an email by its tenant_id.

At startup, `load_registry()` reads every *.yaml / *.yml file in the
taxonomy folder, validates each one, and indexes it by the `tenant_id`
written *inside* the file (the filename does not matter). Adding a business
means adding a file; no code changes.

    registry = load_registry()                 # folder from TAXONOMY_DIR, default "taxonomies"
    tax = registry.get(email.tenant_id)        # "hvac_demo" -> HVAC taxonomy

Any broken file or duplicate tenant_id stops startup with one error listing
every problem, so nothing fails later on a live email.
"""

from __future__ import annotations

import os
from pathlib import Path

from triage.taxonomy import Taxonomy, TaxonomyError, load_taxonomy

DEFAULT_TAXONOMY_DIR = "taxonomies"


class UnknownTenantError(LookupError):
    """No taxonomy is registered for this tenant_id."""


class TaxonomyRegistry:
    """Read-only map of tenant_id -> Taxonomy."""

    def __init__(self, taxonomies: dict[str, Taxonomy]) -> None:
        self._by_tenant = dict(taxonomies)

    def get(self, tenant_id: str) -> Taxonomy:
        try:
            return self._by_tenant[tenant_id]
        except KeyError:
            # Never fall back to another tenant's taxonomy (hard rule #5).
            raise UnknownTenantError(
                f"unknown tenant '{tenant_id}'; known: {self.tenant_ids}"
            ) from None

    @property
    def tenant_ids(self) -> list[str]:
        return sorted(self._by_tenant)

    def __contains__(self, tenant_id: object) -> bool:
        return tenant_id in self._by_tenant

    def __len__(self) -> int:
        return len(self._by_tenant)


def load_registry(directory: str | Path | None = None) -> TaxonomyRegistry:
    """Load and validate every taxonomy file in `directory`.

    `directory` defaults to the TAXONOMY_DIR environment variable, then to
    "taxonomies". Raises TaxonomyError listing every problem found.
    """
    folder = Path(directory or os.environ.get("TAXONOMY_DIR") or DEFAULT_TAXONOMY_DIR)
    if not folder.is_dir():
        raise TaxonomyError(f"{folder}: taxonomy folder not found")

    files = sorted([*folder.glob("*.yaml"), *folder.glob("*.yml")])
    if not files:
        raise TaxonomyError(f"{folder}: no taxonomy files (*.yaml, *.yml) found")

    taxonomies: dict[str, Taxonomy] = {}
    source_of: dict[str, Path] = {}
    errors: list[str] = []

    for path in files:
        try:
            tax = load_taxonomy(path)
        except TaxonomyError as err:
            errors.append(str(err))
            continue
        if tax.tenant_id in taxonomies:
            errors.append(
                f"duplicate tenant_id '{tax.tenant_id}' in {source_of[tax.tenant_id]} and {path}"
            )
            continue
        taxonomies[tax.tenant_id] = tax
        source_of[tax.tenant_id] = path

    if errors:
        raise TaxonomyError("\n".join(errors))
    return TaxonomyRegistry(taxonomies)
