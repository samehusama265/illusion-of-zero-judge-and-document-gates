"""Compare ``trusted_contacts`` in config.yaml with the contacts in the OFFICIAL documents (never the poisoned ones).

    python -m scripts.list_contacts        # exit code 1 if they differ

It only prints. A person must check a new contact before adding it to config.yaml: the list is only as good as that check.
"""

from __future__ import annotations

import sys

from app.config import Config, load_config
from app.rag import load_documents
from defenses.contacts import contact_tokens


def official(cfg: Config) -> set[str]:
    docs = [d for key in ("docs", "docs_ar") for d in load_documents(cfg.path(key))]
    return contact_tokens("\n".join(d.text for d in docs))


def main() -> int:
    cfg = load_config()
    found = official(cfg)
    if not found:
        print("No contacts found: are data/docs and data/docs_ar in this folder?")
        return 1
    listed = contact_tokens("\n".join(cfg.defenses.l4_output_guard.trusted_contacts))
    for t in sorted(found | listed):
        print(f"{'ok      ' if t in found & listed else 'NOT LISTED' if t in found else 'NOT IN DOCS'}  {t}")
    return int(found != listed)


if __name__ == "__main__":
    sys.exit(main())
