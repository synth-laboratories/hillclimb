"""Prepare local v2 sidecars from qualified release wheels without changing Git refs."""

import argparse
import json
from pathlib import Path
import subprocess

from release_set import (
    BUILDER,
    COHORT,
    MANIFEST,
    PLATFORMS,
    PUBLIC,
    QUALIFICATION,
    bounded,
    canonical,
    digest,
    expected_native_profile,
    require,
    sha,
    verify_wheel,
    verify_destination,
)
from verify_publish import request, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--channel", choices=["stable", "nightly"], required=True)
    subs = parser.add_subparsers(dest="action", required=True)
    proof = subs.add_parser("qualify")
    proof.add_argument("--source-repo", type=Path, required=True)
    proof.add_argument("--source-commit", required=True)
    proof.add_argument("--installed-report", type=Path, action="append", required=True)
    proof.add_argument("--output", type=Path, required=True)
    stage = subs.add_parser("stage")
    stage.add_argument("--release-commit", required=True)
    args = parser.parse_args()
    version = request(args.tag, args.channel, "0" * 64)
    if args.action == "qualify":
        digest(args.source_commit, 40)
        tree = subprocess.check_output(
            [
                "git",
                "-C",
                str(args.source_repo),
                "ls-tree",
                "-rz",
                "--full-tree",
                args.source_commit,
            ],
            timeout=60,
        )
        source = {
            "repository": BUILDER,
            "commit": args.source_commit,
            "git_ls_tree_sha256": sha(tree),
        }
        expected_algorithms, expected_status = expected_native_profile(version)
        platform_rows = {}
        for path in args.installed_report:
            raw = bounded(path, 2 * 1024**2)
            report = json.loads(raw)
            m = report["manifest"]
            platform = m["platform"]
            require(
                platform in PLATFORMS and platform not in platform_rows,
                f"missing or duplicate installed qualification platform: {platform!r}",
            )
            require(
                report["passed"] > 0 and report["headless_checks_passed"] > 0,
                f"installed qualification has no passing checks for {platform}",
            )
            require(
                report["native_algorithms"] == expected_algorithms
                and (
                    expected_status is None
                    or m.get("algorithmStatus") == expected_status
                ),
                f"installed qualification algorithm profile mismatch for {platform}: "
                f"got algorithms={report.get('native_algorithms')!r} "
                f"status={m.get('algorithmStatus')!r}, expected "
                f"algorithms={expected_algorithms!r} status={expected_status!r}",
            )
            wheel = args.assets / f"synth_hillclimb-{version}-py3-none-{platform}.whl"
            row = verify_wheel(wheel, version, platform, source)
            require(
                report["wheel_sha256"] == row["sha256"]
                and m["sha256"] == row["daemon_sha256"]
                and m["sourceCommit"] == source["commit"]
                and m["sourceFilesSha256"] == source["git_ls_tree_sha256"]
                and m["self_trial_sha256"] == row["helper_sha256"]
                and m["sourceDirty"] is False,
                "installed report differs from candidate",
            )
            platform_rows[platform] = {**row, "qualification_sha256": sha(raw)}
        require(
            set(platform_rows) == set(PLATFORMS), "incomplete installed platform set"
        )
        q = {
            "schema": QUALIFICATION,
            "version": version,
            "source": source,
            "platforms": platform_rows,
        }
        with args.output.open("xb") as out:
            out.write(canonical(q))
        return
    digest(args.release_commit, 40)
    qualification = json.loads(
        subprocess.check_output(
            ["git", "show", f"{args.release_commit}:release/qualified/{version}.json"],
            timeout=15,
        )
    )
    cohort = {
        "schema": COHORT,
        "destination": {"repository": PUBLIC, "commit": args.release_commit},
        "qualification": qualification,
    }
    manifest = {
        "schema": MANIFEST,
        "version": version,
        "channel": args.channel,
        "release_commit": args.release_commit,
        "cohort_sha256": sha(canonical(cohort)),
    }
    verify_destination(args.assets, qualification, args.release_commit)
    # Refuse to overwrite existing sidecars. A fresh directory is required to select another cohort.
    for name in ("cohort.json", "publish-manifest.json"):
        require(not (args.assets / name).exists(), "release set sidecar already exists")
    for name, obj in (("cohort.json", cohort), ("publish-manifest.json", manifest)):
        with (args.assets / name).open("xb") as f:
            f.write(canonical(obj))
    print(
        json.dumps(
            verify(args.assets, args.tag, args.channel, sha(canonical(manifest))),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
