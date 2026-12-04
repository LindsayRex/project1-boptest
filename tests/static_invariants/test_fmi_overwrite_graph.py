"""Static FMI 2.0 valueReference graph verifier across all compiled BOPTEST wrapped.fmu binaries.

Invariant (Pre-Overwrite Bypass Rule):
    For every SignalExchange.Overwrite block B in a testcase FMU, let vr_u = valueReference(B.u)
    and vr_y = valueReference(B.y). No independent downstream control block (mode switch,
    hysteresis, feedback, heating curve, or actuator) may share vr_u; downstream consumers must
    read vr_y so external control overrides take effect cleanly.
"""

from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import pytest

from tests.support.allure_helpers import Severity, attach_json, epic, feature, severity, story

REPO_ROOT = Path(__file__).resolve().parents[2]
# Further test case roots (os.pathsep separated), e.g. a checkout holding additional compiled FMUs.
EXTRA_ROOTS = [
    Path(p) for p in os.environ.get("BOPTEST_EXTRA_TESTCASES", "").split(os.pathsep) if p
]
ALL_FMUS = sorted(
    {
        fmu.parents[1].name: fmu
        for root in [*reversed(EXTRA_ROOTS), REPO_ROOT / "testcases"]
        for fmu in root.glob("*/models/wrapped.fmu")
    }.values()
)
# Input connectors of a consumer block: u, u1, u[2], u_s, uSet, TRoo_in, ... (not a closed list of names).
INPUT_LEAF = re.compile(r"^(u\d*|u_\w+|u[A-Z]\w*|\w+_in)(\[\d+\])*$")

pytestmark = [
    pytest.mark.static_invariant,
    epic("1. Static FMU & Suite Invariants"),
    feature("FMI Overwrite Signal Graph"),
]

# Audited multi-override cascade couplings where a pre-overwrite baseline signal
# feeds the default `.u` input of a *separate* independently-overridable Overwrite
# block (unlike bestest_air's P0 errCoo.u2, which has NO sibling override block and
# silently breaks mode switching for oveTSetCoo itself):
#
# - multizone_office_simple_air: Economizer.mo:129 feeds `conEco.invSig.u` -> `oveAhu.yRet.u`
#   (controllers may override `hvac_oveAhu_yOA_u` and `hvac_oveAhu_yRet_u` independently).
# - multizone_residential_hydronic: TestCase.mo:1963 feeds `heaCha.TRoo_in` -> `oveTSetSup.u`
#   (supply water temperature reset curve has its own independent override `oveTSetSup_u`).
KNOWN_MULTI_OVERRIDE_CASCADES: dict[str, set[str]] = {
    "multizone_office_simple_air": {"mod.hvac.conEco.invSig.u"},
    "multizone_office_simple_air-retrofit": {"mod.hvac.conEco.invSig.u"},
    "multizone_residential_hydronic": {"mod.heaCha.TRoo_in"},
}


def inspect_fmu_overwrites(fmu_path: Path) -> tuple[list[dict[str, Any]], list[str]]:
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

    bypasses: list[dict[str, Any]] = []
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
        # Overwrite blocks whose default input is this very signal.
        fed_overwrites = [o for o in all_ove_set if name_to_vr.get(f"{o}.u") == vr_u]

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
            if "." not in peer or not INPUT_LEAF.match(peer.split(".")[-1]):
                continue
            peer_parent = peer.rsplit(".", 1)[0]
            # Skip the connector of an enclosing block that merely passes the signal into an overwrite.
            if any(o.startswith(peer_parent + ".") for o in fed_overwrites):
                continue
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


@story("Zero unconnected Overwrite blocks across all 12 compiled FMUs")
@severity(Severity.CRITICAL)
@pytest.mark.parametrize("fmu_path", ALL_FMUS, ids=lambda p: p.parents[1].name)
def test_no_dead_overwrite_blocks(fmu_path: Path) -> None:
    """Every SignalExchange.Overwrite block output (.y) must drive at least one model variable."""
    _, dead = inspect_fmu_overwrites(fmu_path)
    assert dead == [], f"{fmu_path.parents[1].name} has unconnected Overwrite blocks: {dead}"


@story("Zero un-overridable pre-overwrite control bypasses (catches BOP-FMU-01)")
@severity(Severity.BLOCKER)
@pytest.mark.regression
@pytest.mark.parametrize("fmu_path", ALL_FMUS, ids=lambda p: p.parents[1].name)
def test_no_pre_overwrite_control_bypasses(fmu_path: Path) -> None:
    """No un-overridable internal control switch may tap pre-overwrite B.u instead of B.y.

    Audited multi-override cascades (where the upstream signal feeds only the default
    input of a separate independent Overwrite block) are explicitly tracked in
    KNOWN_MULTI_OVERRIDE_CASCADES; any un-overridable bypass — specifically bestest_air's
    Thermostat_T.mo:109 (mod.con.errCoo.u2) — fails loudly until fixed.
    """
    tc_name = fmu_path.parents[1].name
    allowed_cascades = KNOWN_MULTI_OVERRIDE_CASCADES.get(tc_name, set())
    bypasses, _ = inspect_fmu_overwrites(fmu_path)
    unoverridable = []
    documented_cascades = []
    for item in bypasses:
        unexpected = [inp for inp in item["bypassed_inputs"] if inp not in allowed_cascades]
        if unexpected:
            unoverridable.append({**item, "bypassed_inputs": unexpected})
        else:
            documented_cascades.append(item)
    if documented_cascades:
        attach_json(documented_cascades, f"{tc_name}_documented_multi_override_cascades")
    assert unoverridable == [], (
        f"{tc_name} has un-overridable pre-overwrite control bypass(es) in compiled FMU: "
        f"{unoverridable}"
    )
