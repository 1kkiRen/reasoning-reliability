#!/usr/bin/env python3
import importlib.metadata as metadata
import json
import pathlib
import subprocess
import sys
import tempfile

try:
    import packaging.requirements as requirement_parser
    import packaging.utils as packaging_utils
except ModuleNotFoundError:
    import pip._vendor.packaging.requirements as requirement_parser
    import pip._vendor.packaging.utils as packaging_utils


def normalized_requirement(line):
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    return line


def requirement_name(line):
    if line.startswith("-"):
        return None

    try:
        requirement = requirement_parser.Requirement(line)
    except Exception:
        return None

    return packaging_utils.canonicalize_name(requirement.name)


installed_packages = {
    packaging_utils.canonicalize_name(distribution.metadata["Name"])
    for distribution in metadata.distributions()
    if distribution.metadata.get("Name")
}


requested = []
seen_requested = set()
skipped = []

for requirements_path in map(pathlib.Path, sys.argv[1:]):
    if not requirements_path.is_file():
        continue
    for raw_line in requirements_path.read_text().splitlines():
        requirement = normalized_requirement(raw_line)
        if not requirement:
            continue

        name = requirement_name(requirement)
        if name in installed_packages:
            skipped.append(requirement)
            continue

        dedupe_key = name or requirement
        if dedupe_key not in seen_requested:
            requested.append(requirement)
            seen_requested.add(dedupe_key)

if skipped:
    print("Skipping Python requirements already present in the base image:")
    print("\n".join(skipped))

if not requested:
    print("No new top-level Python requirements need to be downloaded.")
    sys.exit(0)

with tempfile.NamedTemporaryFile("w", delete=False) as requirements_file:
    requirements_file.write("\n".join(requested))
    requirements_file.write("\n")
    requested_requirements_path = requirements_file.name

with tempfile.NamedTemporaryFile("w", delete=False) as report_file:
    report_path = report_file.name

subprocess.check_call([
    sys.executable,
    "-m",
    "pip",
    "install",
    "--dry-run",
    "--report",
    report_path,
    "--no-cache-dir",
    "--break-system-packages",
    "-r",
    requested_requirements_path,
])

with open(report_path, encoding="utf-8") as report_file:
    install_report = json.load(report_file)

install_specs = []
seen_install_specs = set()
for item in install_report.get("install", []):
    metadata_name = item.get("metadata", {}).get("name")
    metadata_version = item.get("metadata", {}).get("version")
    if not metadata_name or not metadata_version:
        continue

    canonical_name = packaging_utils.canonicalize_name(metadata_name)
    if canonical_name in installed_packages or canonical_name in seen_install_specs:
        continue

    install_specs.append(f"{metadata_name}=={metadata_version}")
    seen_install_specs.add(canonical_name)

if not install_specs:
    print("The resolver found no packages absent from the base image.")
    sys.exit(0)

print("Installing Python packages absent from the base image:")
print("\n".join(install_specs))
subprocess.check_call([
    sys.executable,
    "-m",
    "pip",
    "install",
    "--no-cache-dir",
    "--break-system-packages",
    "--no-deps",
    *install_specs,
])