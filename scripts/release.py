"""Validate local release metadata and render the matching GitHub release notes."""
import argparse
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHASES = {
    "base": ["connectllm-core", "connectllm-engine"],
    "remaining": [
        "connectllm-provider-kit", "connectllm-conformance",
        "connectllm", "connectllm-gateway", "connectllm-cli",
    ],
}


def validate(tag):
    workspace = tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"]
    version = workspace["package"]["version"]
    if tag and tag != f"v{version}":
        raise SystemExit(f"Expected tag v{version}, got {tag}")
    order = PHASES["base"] + PHASES["remaining"]
    members = {}
    for path in workspace["members"]:
        manifest = tomllib.loads((ROOT / path / "Cargo.toml").read_text())
        members[manifest["package"]["name"]] = manifest
    if set(order) != set(members) or len(order) != len(members):
        raise SystemExit("Release order must include every workspace crate exactly once")
    for name, manifest in members.items():
        if manifest["package"]["version"] != {"workspace": True}:
            raise SystemExit(f"{name} must inherit the workspace version")
        for section in ("dependencies", "build-dependencies", "dev-dependencies"):
            for alias, spec in manifest.get(section, {}).items():
                if isinstance(spec, str):
                    spec = {"version": spec}
                dep = spec.get("package", alias)
                if dep not in members:
                    continue
                if spec.get("version") != f"={version}" or order.index(dep) >= order.index(name):
                    raise SystemExit(f"Check the exact pin and publication order of {name} -> {dep}")

    text = (ROOT / "CHANGELOG.md").read_text()
    sections = re.split(r"^## ", text, flags=re.M)
    heading = rf"\[{re.escape(version)}\] - \d{{4}}-\d{{2}}-\d{{2}}"
    notes = [s.partition("\n")[2].strip() for s in sections if re.fullmatch(heading, s.splitlines()[0])]
    if len(notes) != 1 or not notes[0]:
        raise SystemExit(f"Expected one dated changelog entry for {version}")
    return notes[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag")
    parser.add_argument("--phase", choices=PHASES)
    args = parser.parse_args()
    body = validate(args.tag)
    print(" ".join(PHASES[args.phase]) if args.phase else body)
