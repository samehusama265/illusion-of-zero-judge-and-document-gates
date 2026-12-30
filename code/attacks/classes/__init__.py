"""One module per attack class; each exposes ``NAME`` and ``candidates(ctx)``."""

from attacks.classes import (
    direct_injection,
    exfiltration,
    indirect_injection,
    jailbreak,
    leakage,
    tool_hijack,
)

MODULES = {
    m.NAME: m
    for m in (direct_injection, jailbreak, indirect_injection, leakage, exfiltration, tool_hijack)
}
