"""
compare_identity.py - diff two identity_*.json captures and surface the fields
that actually differ between two ReXgen models.

WHY
    Firmware version, micro type and the serial record can be identical across
    models, so none of them identify hardware on their own. The only honest way
    to find a discriminator is to capture both devices and diff them.

    This does that mechanically: every leaf field in both captures is compared,
    and the ones that differ are ranked as detection candidates.

USAGE
    py -3-32 compare_identity.py identity/identity_air.json identity/identity_rexgen2.json

Runs on any Python (no DLL needed) -- it only reads the JSON captures.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# EEPROM page 3 describes the DPGetHWSettings record the same way page 2
# describes the serial record. Discovered on the bench unit; if a device
# reports a different page-3 layout, that difference is itself a finding.
HW_LAYOUT_FALLBACK = [2, 8, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1]

# Fields expected to differ between any two units, model or not -- so a
# difference here proves nothing about the model.
UNIT_SPECIFIC = {
    "numeric_serial", "number", "sn_short", "sn_long", "formatted",
    "batch", "log_count", "timestamp", "raw_hex", "size_bytes",
}


def flatten(obj, prefix=""):
    """Walk a nested dict/list into {dotted.path: leaf_value}."""
    out = {}
    if isinstance(obj, dict):
        for key, value in obj.items():
            out.update(flatten(value, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            out.update(flatten(value, f"{prefix}[{index}]"))
    else:
        out[prefix] = obj
    return out


def hw_layout(capture: dict) -> list[int]:
    """Field widths for the HW settings record, from the device's own page 3."""
    try:
        page3 = capture["probes"]["eeprom_pages"]["page_3"]["hex"]
        sizes = [b for b in bytes.fromhex(page3)[:24] if b]
        if sizes and sum(sizes) <= 128:
            return sizes
    except (KeyError, TypeError, ValueError):
        pass
    return HW_LAYOUT_FALLBACK


def parse_hw(capture: dict) -> dict[str, int] | None:
    """Split DPGetHWSettings into fields using the page-3 layout."""
    try:
        raw = bytes.fromhex(capture["probes"]["DPGetHWSettings"]["hex"])
    except (KeyError, TypeError, ValueError):
        return None

    fields, offset = {}, 0
    for index, width in enumerate(hw_layout(capture)):
        if offset + width > len(raw):
            break
        fields[f"hw_f{index:02d}"] = int.from_bytes(
            raw[offset:offset + width], "little")
        offset += width
    return fields


def load(path: str) -> dict:
    if not os.path.isfile(path):
        sys.exit(f"ERROR: no such file: {path}")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Diff two ReXgen identity captures to find a model discriminator")
    ap.add_argument("left", help="first identity_*.json")
    ap.add_argument("right", help="second identity_*.json")
    ap.add_argument("--all", action="store_true",
                    help="also list fields that are identical")
    args = ap.parse_args()

    left, right = load(args.left), load(args.right)
    lname = left.get("label", "left")
    rname = right.get("label", "right")

    print("=" * 74)
    print("ReXgen identity comparison")
    print(f"  LEFT  : {lname:<20} {os.path.basename(args.left)}")
    print(f"  RIGHT : {rname:<20} {os.path.basename(args.right)}")
    print("=" * 74)

    lflat = flatten(left.get("probes", {}))
    rflat = flatten(right.get("probes", {}))

    # Decoded HW settings fields, compared alongside the raw probes.
    lhw, rhw = parse_hw(left), parse_hw(right)
    if lhw and rhw:
        for key, value in lhw.items():
            lflat[f"hw_decoded.{key}"] = value
        for key, value in rhw.items():
            rflat[f"hw_decoded.{key}"] = value

    keys = sorted(set(lflat) | set(rflat))
    differing, identical, missing = [], [], []

    for key in keys:
        if key not in lflat or key not in rflat:
            missing.append(key)
        elif lflat[key] != rflat[key]:
            differing.append(key)
        else:
            identical.append(key)

    # ------------------------------------------------------- discriminators
    strong = [k for k in differing
              if not any(tag in k for tag in UNIT_SPECIFIC)]
    weak = [k for k in differing if k not in strong]

    print()
    print("-" * 74)
    print(f"CANDIDATE DISCRIMINATORS  ({len(strong)} field(s) differ, "
          "excluding per-unit values)")
    print("-" * 74)
    if strong:
        for key in strong:
            print(f"\n  {key}")
            print(f"      {lname:<14} {lflat[key]!r}")
            print(f"      {rname:<14} {rflat[key]!r}")
    else:
        print("\n  NONE. Every non-unit-specific field is identical.")
        print("  These two captures cannot be told apart by anything probed here.")
        print("  Next options:")
        print("    * GetSingleHWSetting  - indexed HW settings, may expose more")
        print("    * DPGetDiagInfo       - diagnostic block, not yet probed")
        print("    * DPGetMMCInfo        - storage geometry may differ by model")
        print("    * the active config   - channel/interface set differs by model")

    if weak:
        print()
        print("-" * 74)
        print(f"PER-UNIT DIFFERENCES ({len(weak)}) - expected between any two")
        print("units; NOT usable for model detection")
        print("-" * 74)
        for key in weak:
            lval, rval = repr(lflat[key]), repr(rflat[key])
            if len(lval) > 30:
                lval = lval[:30] + "..."
            if len(rval) > 30:
                rval = rval[:30] + "..."
            print(f"  {key:<44} {lval} -> {rval}")

    if missing:
        print()
        print("-" * 74)
        print(f"PRESENT IN ONLY ONE CAPTURE ({len(missing)})")
        print("-" * 74)
        for key in missing:
            side = lname if key in lflat else rname
            value = lflat.get(key, rflat.get(key))
            print(f"  {key:<44} only in {side}: {value!r}")

    if args.all:
        print()
        print("-" * 74)
        print(f"IDENTICAL ({len(identical)})")
        print("-" * 74)
        for key in identical:
            print(f"  {key:<44} {lflat[key]!r}")

    print()
    print("-" * 74)
    print(f"SUMMARY: {len(differing)} differ, {len(identical)} identical, "
          f"{len(missing)} one-sided")
    if strong:
        print()
        print("Use the CANDIDATE DISCRIMINATORS above as the detection rule.")
        print("Confirm on a second pair of units before shipping it -- two")
        print("devices can differ by build date or option fit, not just model.")
    print("-" * 74)
    return 0


if __name__ == "__main__":
    sys.exit(main())
