"""Static FMI 2.0 valueReference graph verifier across all compiled BOPTEST wrapped.fmu binaries.

Invariant (Pre-Overwrite Bypass Rule):
    For every SignalExchange.Overwrite block B in a testcase FMU, let vr_u = valueReference(B.u)
    and vr_y = valueReference(B.y). No independent downstream control block (mode switch,
    hysteresis, feedback, heating curve, or actuator) may share vr_u; downstream consumers must
    read vr_y so external control overrides take effect cleanly.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
ALL_FMUS = sorted((REPO_ROOT / "testcases").glob("*/models/wrapped.fmu"))


def inspect_fmu_overwrites(fmu_path: Path) -> tuple[list[dict[str, object]], list[str]]:
    """Return (pre_overwrite_bypasses, dead_overwrites) found in wrapped.fmu modelDescription.xml."""
    with zipfile.ZipFile(fmu_path) as zf:
        root = ET.fromstring(zf.read("modelDescription.xml"))

    vr_to_names: dict[str, list[str]] = defaultdict(list)
    name_to_vr: dict[str, str] = {}
    for sv in root.findall(".//ScalarVariable"):
        name = sv.attrib["name"]
        vr = sv.attrib["valueReference"]
        vr_to_names[vr].append(name)
        name_to_vr[name] = vr

    ove_prefixes = sorted(
        n[: -len(".boptestOverwrite")] for n in name_to_vr if n.endswith(".boptestOverwrite")
    )
    all_ove_set = set(ove_prefixes)

    bypasses: list[dict[str, object]] = []
    dead: list[str] = []

    for pfx in ove_prefixes:
        u_key = f"{pfx}.u"
        y_key = f"{pfx}.y"
        vr_y = name_to_vr.get(y_key)
        if vr_y is not None:
            downstream_y = [
                p for p in vr_to_names[vr_y] if not p.startswith(pfx + ".") and not p.endswith("_y")
            ]
            if not downstream_y:
                dead.append(pfx)

        if u_key not in name_to_vr:
            continue
        vr_u = name_to_vr[u_key]
        peers = vr_to_names[vr_u]

        # Collect upstream generator parent prefixes (non-overwrite blocks producing .y).
        gen_parents: set[str] = set()
        for p in peers:
            if p.endswith((".y", ".y[1]", ".y[2]", ".y[3]", ".y[4]")):
                gp = p.rsplit(".", 1)[0]
                if gp not in all_ove_set and not any(gp.startswith(o + ".") for o in all_ove_set):
                    gen_parents.add(gp)
                    if "." in gp:
                        gen_parents.add(gp.rsplit(".", 1)[0])

        # Flag independent downstream consumer inputs tapping pre-overwrite vr_u.
        leaks: list[str] = []
        for peer in peers:
            # Skip any overwrite block's own inputs/switches (including sibling overwrites sharing a source).
            if any(peer == o or peer.startswith(o + ".") for o in all_ove_set):
                continue
            # Skip internal anti-windup / limiter feedback inside the upstream PID generator.
            if any(k in peer for k in (".addSat.", ".antWinErr.", ".lim.", ".limiter.")):
                continue
            leaf = peer.split(".")[-1]
            is_input_leaf = leaf in (
                "u",
                "u1",
                "u2",
                "u3",
                "u_s",
                "u_m",
                "u_in",
                "uIn",
                "TRoo_in",
                "T_in",
            ) or leaf.startswith(("u[", "u1[", "u2[", "u3["))
            if not is_input_leaf:
                continue
            peer_parent = peer.rsplit(".", 1)[0]
            if peer_parent in gen_parents:
                continue
            # Skip if this signal is itself the output of an *upstream* overwrite block cascading down.
            if any(
                p.endswith(".y") and p[: -len(".y")] in all_ove_set and p[: -len(".y")] != pfx
                for p in peers
            ):
                continue
            leaks.append(peer)

        if leaks:
            bypasses.append(
                {
                    "overwrite": pfx,
                    "vr_u": vr_u,
                    "vr_y": vr_y,
                    "generators": sorted(gen_parents),
                    "bypassed_inputs": sorted(leaks),
                }
            )

    return bypasses, dead


@pytest.mark.parametrize("fmu_path", ALL_FMUS, ids=lambda p: p.parents[1].name)
def test_no_dead_overwrite_blocks(fmu_path: Path) -> None:
    """Every SignalExchange.Overwrite block output (.y) must drive at least one model variable."""
    _, dead = inspect_fmu_overwrites(fmu_path)
    assert dead == [], f"{fmu_path.parents[1].name} has unconnected Overwrite blocks: {dead}"


@pytest.mark.parametrize("fmu_path", ALL_FMUS, ids=lambda p: p.parents[1].name)
def test_no_pre_overwrite_control_bypasses(fmu_path: Path) -> None:
    """No downstream control switch/block may tap pre-overwrite B.u instead of post-overwrite B.y.

    Known upstream hazards documented in the audit dossier are strictly asserted — in particular,
    bestest_air's Thermostat_T.mo:109 (mod.con.errCoo.u2 sharing vr_u with mod.con.TSetCoo.y[1])
    MUST fail on unpatched master and MUST pass once fixed.
    """
    bypasses, _ = inspect_fmu_overwrites(fmu_path)
    assert bypasses == [], (
        f"{fmu_path.parents[1].name} has pre-overwrite signal bypass(es) in compiled FMU: "
        f"{bypasses}"
    )
