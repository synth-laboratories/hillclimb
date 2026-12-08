"""Offline verification of the three platform wheels in a v2 release set."""

from __future__ import annotations

import base64
import csv
from email.parser import BytesParser
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import tomllib
import zipfile

PLATFORMS = ("macosx_11_0_arm64", "manylinux_2_28_aarch64", "manylinux_2_28_x86_64")
MANIFEST = "synth-hillclimb.publish-manifest.v2"
COHORT = "synth-hillclimb.release-cohort.v2"
QUALIFICATION = "synth-hillclimb.binary-qualification.v1"
PUBLIC = "synth-laboratories/hillclimb"
BUILDER = "synth-laboratories/hillclimb-beta"
DAEMON = "hillclimb/native/hillclimb-daemon"
HELPER = "hillclimb/native/hillclimb-self-trial-mcp"
MIB = 1024**2
DAEMON_MAX_MIB = 64
MEMBER_MAX_MIB = 32
NATIVE_ALGORITHM_PROFILES: dict[
    tuple[int, int], tuple[tuple[str, ...], dict[str, str] | None]
] = {
    (0, 2): (("gepa",), None),
    (0, 3): (
        ("gepa", "autoresearch", "autoresearch-swarms"),
        {
            "gepa": "supported",
            "autoresearch": "experimental",
            "autoresearch-swarms": "experimental",
        },
    ),
}


def expected_native_profile(
    version: str,
) -> tuple[list[str], dict[str, str] | None]:
    """Return expected native (algorithms, algorithmStatus) for a release version."""
    parts = version.split(".dev", 1)[0].split(".")
    require(
        len(parts) == 3 and all(p.isdigit() for p in parts),
        f"invalid release version: {version!r}",
    )
    series = (int(parts[0]), int(parts[1]))
    profile = NATIVE_ALGORITHM_PROFILES.get(series)
    require(
        profile is not None,
        f"no native algorithm profile configured for version {version!r}",
    )
    algorithms, status = profile
    return list(algorithms), dict(status) if status is not None else None


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode() + b"\n"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bounded(path, limit):
    require(path.is_file() and not path.is_symlink(), "unsafe release asset")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    require(len(data) <= limit, "release asset exceeds bound")
    return data


def digest(value, length=64):
    require(
        isinstance(value, str) and re.fullmatch("[0-9a-f]{%d}" % length, value),
        "invalid digest",
    )


def verify_wheel(path, version, platform, source):
    name = f"synth_hillclimb-{version}-py3-none-{platform}.whl"
    require(platform in PLATFORMS and path.name == name, "wheel selection mismatch")
    data = bounded(path, 64 * MIB)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
        names = set(archive.namelist())
        require(
            len(names) == len(entries) <= 512
            and sum(e.file_size for e in entries) <= 96 * MIB,
            "ambiguous or oversized wheel",
        )
        for e in entries:
            p = PurePosixPath(e.filename)
            require(
                p.as_posix() == e.filename
                and not p.is_absolute()
                and ".." not in p.parts
                and "\\" not in e.filename
                and not stat.S_ISLNK(e.external_attr >> 16)
                and not e.is_dir()
                and not e.flag_bits & 1,
                "unsafe wheel member",
            )
            limit = (DAEMON_MAX_MIB if e.filename == DAEMON else MEMBER_MAX_MIB) * MIB
            require(
                e.file_size <= limit,
                f"wheel member exceeds bound: {e.filename} ({e.file_size} > {limit})",
            )
        di = f"synth_hillclimb-{version}.dist-info/"
        meta = BytesParser().parsebytes(archive.read(di + "METADATA"))
        wheel = BytesParser().parsebytes(archive.read(di + "WHEEL"))
        require(
            meta["Name"] == "synth-hillclimb"
            and meta["Version"] == version
            and meta["License-Expression"] == "Apache-2.0"
            and wheel.get_all("Tag") == ["py3-none-" + platform],
            "wheel metadata or platform mismatch",
        )
        rec = list(csv.reader(io.StringIO(archive.read(di + "RECORD").decode())))
        require(
            len(rec) == len(names) and {r[0] for r in rec} == names,
            "incomplete or duplicated RECORD",
        )
        for member, expected, size in rec:
            if member == di + "RECORD":
                require(not expected and not size, "RECORD self hash")
                continue
            member_data = archive.read(member)
            encoded = (
                base64.urlsafe_b64encode(hashlib.sha256(member_data).digest())
                .decode()
                .rstrip("=")
            )
            require(
                expected == "sha256=" + encoded and size == str(len(member_data)),
                "RECORD digest mismatch",
            )
        expected_algorithms, expected_status = expected_native_profile(version)
        m = json.loads(archive.read("hillclimb/native/manifest.json"))
        native = sha(archive.read(DAEMON))
        helper = sha(archive.read(HELPER))
        require(
            m["version"] == version
            and m["channel"] == "release"
            and m["algorithms"] == expected_algorithms
            and (
                expected_status is None
                or m.get("algorithmStatus") == expected_status
            )
            and m["platform"] == platform
            and m["sourceDirty"] is False
            and m["sourceCommit"] == source["commit"]
            and m["sourceFilesSha256"] == source["git_ls_tree_sha256"]
            and m["sha256"] == native
            and m["self_trial_sha256"] == helper,
            "native build manifest mismatch",
        )
    return {
        "filename": name,
        "sha256": sha(data),
        "daemon_sha256": native,
        "helper_sha256": helper,
    }


def verify_destination(assets, qualification, commit):
    """Bind the public Python/data tree and reviewed builder identity to an actual local Git commit."""
    digest(commit, 40)

    def git(*args):
        return subprocess.check_output(["git", *args], timeout=30)

    version = qualification["version"]
    project = tomllib.loads(
        git("show", commit + ":hillclimb-cli/pyproject.toml").decode()
    )["project"]
    require(
        project["name"] == "synth-hillclimb" and project["version"] == version,
        "public project version mismatch",
    )
    require(
        git("show", f"{commit}:release/qualified/{version}.json")
        == canonical(qualification),
        "public destination lacks exact reviewed native qualification",
    )
    prefix = "hillclimb-cli/src/"
    entries = git("ls-tree", "-rz", commit, "--", prefix + "hillclimb").split(b"\0")
    tree = {}
    for entry in filter(None, entries):
        metadata, path = entry.split(b"\t", 1)
        mode, typ, blob = metadata.split()
        require(
            mode in (b"100644", b"100755") and typ == b"blob",
            "unsafe public package source",
        )
        tree[path.decode().removeprefix(prefix)] = blob.decode()
    for platform in PLATFORMS:
        filename = f"synth_hillclimb-{version}-py3-none-{platform}.whl"
        with zipfile.ZipFile(assets / filename) as archive:
            members = {
                n
                for n in archive.namelist()
                if n.startswith("hillclimb/") and not n.startswith("hillclimb/native/")
            }
            if members != set(tree):
                missing_in_tree = sorted(members - set(tree))
                extra_in_tree = sorted(set(tree) - members)
                raise ValueError(
                    "public package file list mismatch: "
                    f"missing_in_tree={missing_in_tree[:5]} ({len(missing_in_tree)}), "
                    f"extra_in_tree={extra_in_tree[:5]} ({len(extra_in_tree)})"
                )
            for n in members:
                data = archive.read(n)
                h = hashlib.sha1(
                    b"blob " + str(len(data)).encode() + b"\0" + data
                ).hexdigest()
                require(h == tree[n], "public package file differs from wheel")


def verify_set(
    assets, manifest, tag, channel, version, check_git, check_destination=False
):
    require(
        set(manifest)
        == {"schema", "version", "channel", "cohort_sha256", "release_commit"}
        and manifest["schema"] == MANIFEST
        and manifest["version"] == version
        and manifest["channel"] == channel,
        "release set selection mismatch",
    )
    digest(manifest["release_commit"], 40)
    raw = bounded(assets / "cohort.json", 65536)
    cohort = json.loads(raw)
    require(
        set(cohort) == {"schema", "destination", "qualification"}
        and cohort["schema"] == COHORT
        and raw == canonical(cohort)
        and sha(raw) == manifest["cohort_sha256"],
        "invalid release set cohort",
    )
    require(
        cohort["destination"]
        == {"repository": PUBLIC, "commit": manifest["release_commit"]},
        "public release destination mismatch",
    )
    q = cohort["qualification"]
    require(
        set(q) == {"schema", "version", "source", "platforms"}
        and q["schema"] == QUALIFICATION
        and q["version"] == version
        and set(q["platforms"]) == set(PLATFORMS),
        "qualification set mismatch",
    )
    source = q["source"]
    require(
        set(source) == {"repository", "commit", "git_ls_tree_sha256"}
        and source["repository"] == BUILDER,
        "unrecognized native source",
    )
    digest(source["commit"], 40)
    digest(source["git_ls_tree_sha256"])
    expected = {f"synth_hillclimb-{version}-py3-none-{p}.whl" for p in PLATFORMS}
    require(
        {p.name for p in assets.glob("*.whl")} == expected,
        "missing or unselected wheels present",
    )
    selection = {}
    for platform in PLATFORMS:
        row = q["platforms"][platform]
        digest(row["qualification_sha256"])
        result = verify_wheel(
            assets / f"synth_hillclimb-{version}-py3-none-{platform}.whl",
            version,
            platform,
            source,
        )
        require(
            row == {**result, "qualification_sha256": row["qualification_sha256"]},
            "qualified wheel differs",
        )
        selection[result["filename"]] = result["sha256"]
    if check_git:

        def git(*args):
            return subprocess.check_output(["git", *args], timeout=15)

        commit = manifest["release_commit"]
        require(
            git("rev-parse", f"refs/tags/{tag}^{{commit}}").decode().strip() == commit,
            "public tag mismatch",
        )
        subprocess.run(
            [
                "git",
                "merge-base",
                "--is-ancestor",
                commit,
                "origin/" + ("nightly" if channel == "nightly" else "main"),
            ],
            check=True,
            timeout=15,
        )
    if check_git or check_destination:
        verify_destination(assets, q, manifest["release_commit"])
    return {
        "version": version,
        "wheels": selection,
        "source_commit": source["commit"],
        "release_commit": manifest["release_commit"],
        "cohort_sha256": manifest["cohort_sha256"],
    }
