"""Check tracked paths, links, locks and container recipe parity without third-party dependencies."""

import json
import re
import shlex
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT_FILES = set(
    "README.md LICENSE NOTICE THIRD_PARTY.md CONTRIBUTING.md AGENTS.md ROADMAP.md CHANGELOG.md pyproject.toml .gitignore .gitattributes .git-blame-ignore-revs .pre-commit-config.yaml".split()
)
DIRECTORIES = set("src tests docs deploy configs scripts .github".split())


def repository_errors():
    files = subprocess.check_output(["git", "ls-files", "-z"]).decode().strip("\0").split("\0")
    errors = [f"Missing {name}" for name in ROOT_FILES.difference(files)]
    for name in files:
        path = Path(name)
        if (len(path.parts) == 1 and name not in ROOT_FILES) or (
            len(path.parts) > 1 and path.parts[0] not in DIRECTORIES
        ):
            errors.append(f"Unexpected path {name}")
        if not path.is_file():
            errors.append(f"Missing {name}")
            continue
        if (
            path.suffix.lower() in {".whl", ".safetensors", ".sif", ".sqfs"}
            or path.stat().st_size > 2_000_000
        ):
            errors.append(f"Keep build outputs and large files out of Git ({name})")
        if path.parts[0] == "configs" and path.suffix != ".yaml":
            errors.append(f"Expected serving YAML at {path}")
        if path.suffix != ".md":
            continue
        for link in re.findall(r"\[[^\]\n]*\]\(([^)\s]+)\)", path.read_text(encoding="utf8")):
            url = urlsplit(link)
            if url.scheme or not url.path:
                continue
            dest = (path.parent / unquote(url.path)).resolve()
            if not dest.is_relative_to(Path.cwd()) or not dest.exists():
                errors.append(f"Broken link in {path} to {link}")
            elif dest.is_file() and dest.relative_to(Path.cwd()).as_posix() not in files:
                errors.append(f"Untracked link in {path} to {link}")
    return errors


def continuations(text):
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        while line.endswith("\\") and index + 1 < len(lines):
            index += 1
            line = line[:-1] + " " + lines[index].strip()
        yield line
        index += 1


def docker_instructions(text):
    instructions = []
    for line in continuations(text):
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=1)
        instructions.append((parts[0].upper(), parts[1] if len(parts) > 1 else ""))
    return instructions


def docker_env(instructions):
    env = {}
    for instruction, args in instructions:
        if instruction != "ENV":
            continue
        for token in shlex.split(args):
            key, separator, value = token.partition("=")
            if separator:
                env[key] = value
    return env


def docker_copies(instructions):
    copies = []
    for instruction, args in instructions:
        if instruction != "COPY":
            continue
        tokens = shlex.split(args)
        flags = []
        while tokens and tokens[0].startswith("--"):
            flags.append(tokens.pop(0))
        if len(tokens) < 2:
            copies.append((tuple(flags), tuple(tokens), ""))
        else:
            copies.append((tuple(flags), tuple(tokens[:-1]), tokens[-1]))
    return copies


def docker_labels(instructions):
    labels = []
    for instruction, args in instructions:
        if instruction != "LABEL":
            continue
        for token in shlex.split(args):
            key, separator, value = token.partition("=")
            labels.append((key, value if separator else None))
    return labels


def docker_exec(instructions, name):
    matches = [args for instruction, args in instructions if instruction == name]
    if len(matches) != 1:
        return None
    try:
        value = json.loads(matches[0])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, list) else None


def section(text, name):
    match = re.search(rf"(?ms)^%{name}\n(.*?)(?=^%|\Z)", text)
    return match.group(1) if match else ""


def apptainer_lines(text, name):
    lines = []
    for line in continuations(section(text, name)):
        if not line or line.startswith("#"):
            continue
        lines.append(shlex.split(line))
    return lines


def apptainer_environment(text):
    env = {}
    for line in section(text, "environment").splitlines():
        match = re.match(r"\s*export\s+([A-Za-z_][A-Za-z0-9_]*)=(.*?)\s*$", line)
        if match:
            env[match.group(1)] = match.group(2).strip("\"'")
    return env


def apptainer_labels(text):
    labels = []
    for line in section(text, "labels").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        key, separator, value = text.partition(" ")
        labels.append((key, value.strip() if separator else None))
    return labels


def option_values(tokens, flag):
    values = []
    for index, token in enumerate(tokens):
        if token == flag and index + 1 < len(tokens):
            values.append(tokens[index + 1])
        elif token.startswith(flag + "="):
            values.append(token.split("=", 1)[1])
    return values


def build_script_errors(text):
    errors = []
    version_arg = "VERSION=$version"
    lines = [line for line in continuations(text) if line and not line.startswith("#")]
    if not any(re.match(r"^version=.*pyproject\.toml", line) for line in lines):
        errors.append("Build helper does not read the version from pyproject.toml")
    docker_lines = [line for line in lines if line.startswith("docker build ")]
    if len(docker_lines) != 1:
        errors.append("Build helper must contain one Docker build command")
    else:
        tokens = shlex.split(docker_lines[0])
        if option_values(tokens, "--build-arg") != [version_arg]:
            errors.append("Build helper does not pass VERSION to Docker")
        if option_values(tokens, "-f") != ["deploy/docker/Dockerfile"] or not tokens or tokens[-1] != "-":
            errors.append("Build helper does not build the Dockerfile from the archive")
    opts_lines = [line for line in lines if re.match(r"^opts=\(", line)]
    if len(opts_lines) != 1:
        errors.append("Build helper must define one Apptainer options array")
    else:
        match = re.fullmatch(r"opts=\((.*)\)", opts_lines[0])
        tokens = shlex.split(match.group(1)) if match else []
        if option_values(tokens, "--build-arg") != [version_arg]:
            errors.append("Build helper does not pass VERSION to Apptainer")
        if "--force" not in tokens:
            errors.append("Build helper does not force Apptainer builds")
    apptainer_lines = [line for line in lines if line.startswith("apptainer build ")]
    if len(apptainer_lines) != 1:
        errors.append("Build helper must contain one Apptainer build command")
    else:
        tokens = shlex.split(apptainer_lines[0])
        if "${opts[@]}" not in tokens:
            errors.append("Build helper does not use the Apptainer options array")
        if tokens[-1] != "deploy/apptainer/apptainer.def":
            errors.append("Build helper does not use the Apptainer recipe")
    return errors


def recipe_errors(dockerfile, apptainer, build_script, image, version):
    errors = []
    digest = image.split("@", 1)[1]
    base_image = image.partition("@")[0]
    try:
        instructions = docker_instructions(dockerfile)
        docker_copies_actual = docker_copies(instructions)
        docker_labels_actual = docker_labels(instructions)
        runs_actual = [shlex.split(args) for instruction, args in instructions if instruction == "RUN"]
        froms_actual = [shlex.split(args) for instruction, args in instructions if instruction == "FROM"]
        args_actual = [args for instruction, args in instructions if instruction == "ARG"]
        env_actual = docker_env(instructions)
        apptainer_files_actual = apptainer_lines(apptainer, "files")
        apptainer_post_actual = apptainer_lines(apptainer, "post")
        apptainer_runscript_actual = apptainer_lines(apptainer, "runscript")
        labels_actual = apptainer_labels(apptainer)
        env_apptainer = apptainer_environment(apptainer)
    except ValueError:
        return ["Malformed container recipe syntax"]

    expected_froms = [[image, "AS", "builder"], [image]]
    if froms_actual != expected_froms:
        errors.append("Docker base image or stage drift")
    if re.findall(r"(?im)^From:\s*(\S+)\s*$", apptainer) != [image]:
        errors.append("Apptainer base image drift")

    if not version:
        errors.append("Missing project version")
    if args_actual != [f"VERSION={version}", f"VERSION={version}"]:
        errors.append("Docker VERSION defaults differ from pyproject.toml")

    expected_copies = [
        ((), ("pyproject.toml", "README.md", "LICENSE", "NOTICE", "THIRD_PARTY.md"), "/src/"),
        ((), ("src/",), "/src/src/"),
        (
            ("--from=builder",),
            ("/tmp/wheels/vllm_cdna2-${VERSION}-py3-none-any.whl",),
            "/tmp/wheels/",
        ),
        ((), ("src/vllm_cdna2/data/mooncake.lock.json",), "/opt/cdna2/mooncake.lock.json"),
        ((), ("scripts/install_mooncake.py",), "/opt/cdna2/install_mooncake.py"),
        ((), ("configs/",), "/opt/cdna2/configs/"),
        ((), ("scripts/smoke.py",), "/opt/cdna2/smoke.py"),
        ((), ("scripts/mooncake_smoke.py",), "/opt/cdna2/mooncake_smoke.py"),
    ]
    if docker_copies_actual != expected_copies:
        errors.append("Docker COPY instructions differ from the expected source and runtime inputs")

    expected_docker_labels = [
        ("org.opencontainers.image.title", "vllm-cdna2"),
        ("org.opencontainers.image.version", "${VERSION}"),
        ("org.opencontainers.image.base.name", base_image),
        ("org.opencontainers.image.base.digest", digest),
    ]
    if sorted(docker_labels_actual, key=lambda item: item[0]) != sorted(
        expected_docker_labels, key=lambda item: item[0]
    ):
        errors.append("Docker labels differ from version, name or runtime lock digest")

    expected_runs = [
        [
            "python",
            "-m",
            "pip",
            "wheel",
            "--no-build-isolation",
            "--no-index",
            "--no-deps",
            "--no-cache-dir",
            "--wheel-dir",
            "/tmp/wheels",
            "/src",
            "&&",
            "set",
            "--",
            "/tmp/wheels/vllm_cdna2-${VERSION}-*.whl",
            "&&",
            "test",
            "-f",
            "$1",
            "&&",
            "test",
            "$#",
            "-eq",
            "1",
        ],
        [
            "python",
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--no-cache-dir",
            "/tmp/wheels/vllm_cdna2-${VERSION}-py3-none-any.whl",
            "&&",
            "python",
            "/opt/cdna2/install_mooncake.py",
            "/opt/cdna2/mooncake.lock.json",
            "&&",
            "rm",
            "-f",
            "/opt/cdna2/install_mooncake.py",
            "&&",
            "rm",
            "-rf",
            "/tmp/wheels",
            "&&",
            "mkdir",
            "-p",
            "/models",
            "/scratch",
        ],
        [
            "chmod",
            "644",
            "/opt/cdna2/smoke.py",
            "/opt/cdna2/mooncake_smoke.py",
            "/opt/cdna2/mooncake.lock.json",
            "/opt/cdna2/configs/*.yaml",
            "&&",
            "python",
            "/opt/cdna2/mooncake_smoke.py",
            "/opt/cdna2/mooncake.lock.json",
        ],
    ]
    if runs_actual != expected_runs:
        errors.append("Docker RUN commands differ from the expected wheel, install or permission steps")

    expected_environment = {
        "VLLM_USE_RUST_FRONTEND": "0",
        "VLLM_ROCM_USE_AITER": "0",
        "VLLM_NO_USAGE_STATS": "1",
        "VLLM_CDNA2_ENABLE": "1",
        "VLLM_CDNA2_PROFILE": "default",
    }
    if env_actual != expected_environment:
        errors.append("Docker ENV differs from the expected runtime environment")
    if env_apptainer != expected_environment or env_actual != env_apptainer:
        errors.append("Docker ENV and Apptainer %environment differ")

    if docker_exec(instructions, "ENTRYPOINT") != ["vllm"]:
        errors.append("Docker entrypoint drift")
    if docker_exec(instructions, "CMD") != ["--help"]:
        errors.append("Docker command drift")

    expected_files = [
        ["pyproject.toml", "/opt/build/pyproject.toml"],
        ["README.md", "/opt/build/README.md"],
        ["LICENSE", "/opt/build/LICENSE"],
        ["NOTICE", "/opt/build/NOTICE"],
        ["THIRD_PARTY.md", "/opt/build/THIRD_PARTY.md"],
        ["src", "/opt/build/src"],
        ["configs", "/opt/build/configs"],
        ["scripts/install_mooncake.py", "/opt/build/install_mooncake.py"],
        ["scripts/mooncake_smoke.py", "/opt/build/mooncake_smoke.py"],
        ["scripts/smoke.py", "/opt/build/smoke.py"],
    ]
    if apptainer_files_actual != expected_files:
        errors.append("Apptainer %files differs from the expected source inputs")

    expected_post = [
        ["set", "-eu"],
        ["VERSION={{ VERSION }}"],
        [
            "python",
            "-m",
            "pip",
            "wheel",
            "--no-build-isolation",
            "--no-index",
            "--no-deps",
            "--no-cache-dir",
            "--wheel-dir",
            "/opt/wheels",
            "/opt/build",
        ],
        ["set", "--", "/opt/wheels/vllm_cdna2-$VERSION-*.whl"],
        ["test", "-f", "$1", "&&", "test", "$#", "-eq", "1"],
        ["python", "-m", "pip", "install", "--no-deps", "--no-cache-dir", "$1"],
        [
            "python",
            "/opt/build/install_mooncake.py",
            "/opt/build/src/vllm_cdna2/data/mooncake.lock.json",
        ],
        ["mkdir", "-p", "/opt/cdna2/configs", "/models", "/scratch"],
        ["cp", "/opt/build/configs/*.yaml", "/opt/cdna2/configs/"],
        ["cp", "/opt/build/smoke.py", "/opt/cdna2/smoke.py"],
        ["cp", "/opt/build/mooncake_smoke.py", "/opt/cdna2/mooncake_smoke.py"],
        [
            "cp",
            "/opt/build/src/vllm_cdna2/data/mooncake.lock.json",
            "/opt/cdna2/mooncake.lock.json",
        ],
        [
            "chmod",
            "644",
            "/opt/cdna2/smoke.py",
            "/opt/cdna2/mooncake_smoke.py",
            "/opt/cdna2/mooncake.lock.json",
            "/opt/cdna2/configs/*.yaml",
        ],
        ["python", "/opt/cdna2/mooncake_smoke.py", "/opt/cdna2/mooncake.lock.json"],
        ["rm", "-rf", "/opt/wheels", "/opt/build"],
    ]
    if apptainer_post_actual != expected_post:
        errors.append("Apptainer %post commands differ from the expected build or install steps")

    expected_apptainer_labels = [
        ("org.opencontainers.image.title", "vllm-cdna2"),
        ("org.opencontainers.image.version", "{{ VERSION }}"),
        ("org.opencontainers.image.base.name", base_image),
        ("org.opencontainers.image.base.digest", digest),
    ]
    if sorted(labels_actual, key=lambda item: item[0]) != sorted(
        expected_apptainer_labels, key=lambda item: item[0]
    ):
        errors.append("Apptainer %labels differ from version, name or runtime lock digest")

    if apptainer_runscript_actual != [["exec", "vllm", "$@"]]:
        errors.append("Apptainer runscript drift")

    errors.extend(build_script_errors(build_script))
    return errors


def mooncake_lock_errors(lock, runtime_lock):
    errors = []
    package = "mooncake-transfer-engine-rocm"
    if not isinstance(lock, dict) or lock.get("schema_version") != 1:
        return ["Invalid Mooncake lock schema"]
    if lock.get("package") != package:
        errors.append("Mooncake lock package differs from the pinned wheel")
    version = lock.get("version")
    if not isinstance(version, str) or not re.fullmatch(r"\d+\.\d+\.\d+", version):
        errors.append("Invalid Mooncake version")
    tags = [lock.get(key) for key in ("python_tag", "abi_tag", "platform_tag")]
    if not all(isinstance(tag, str) and re.fullmatch(r"[a-z0-9_]+", tag) for tag in tags):
        errors.append("Invalid Mooncake wheel tags")
    else:
        python_tag, abi_tag, platform_tag = tags
        if not re.fullmatch(r"cp\d{3}", python_tag) or abi_tag != python_tag:
            errors.append("Mooncake lock must select a CPython wheel")
        if not platform_tag.startswith("manylinux_") or not platform_tag.endswith("_x86_64"):
            errors.append("Mooncake lock must select a manylinux x86_64 wheel")
        if isinstance(version, str):
            filename = f"mooncake_transfer_engine_rocm-{version}-{python_tag}-{abi_tag}-{platform_tag}.whl"
            if lock.get("filename") != filename:
                errors.append("Mooncake lock filename does not match version and tags")
    digest = lock.get("sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        errors.append("Invalid Mooncake wheel SHA-256")
    url = lock.get("url")
    if not isinstance(url, str):
        errors.append("Missing Mooncake wheel URL")
    else:
        parsed = urlsplit(url)
        filename = lock.get("filename")
        if (
            parsed.scheme != "https"
            or parsed.netloc != "files.pythonhosted.org"
            or parsed.query
            or parsed.fragment
            or not isinstance(filename, str)
            or parsed.path.rsplit("/", 1)[-1] != filename
        ):
            errors.append("Mooncake wheel URL is not a pinned HTTPS files.pythonhosted.org URL")
    if lock.get("requires_python") != ">=3.10" or lock.get("license") != "Apache-2.0":
        errors.append("Unexpected Mooncake wheel requires-python or licence")
    if lock.get("source") != "https://github.com/kvcache-ai/Mooncake":
        errors.append("Unexpected Mooncake source")
    runtime = lock.get("runtime")
    if not isinstance(runtime, dict):
        errors.append("Missing Mooncake tested runtime combination")
    else:
        for key in ("vllm", "vllm_commit", "rocm", "stock_image"):
            if runtime.get(key) != runtime_lock.get(key):
                errors.append(f"Mooncake tested {key} differs from runtime.lock.json")
        expected_build = f"{runtime_lock['vllm']}+rocm{runtime_lock['rocm'].replace('.', '')}"
        if runtime.get("vllm_build") != expected_build:
            errors.append("Mooncake tested vllm_build differs from runtime.lock.json")
        for key in ("python", "glibc", "torch", "hip"):
            value = runtime.get(key)
            if not isinstance(value, str) or not re.fullmatch(r"[0-9][0-9A-Za-z.+_-]*", value):
                errors.append(f"Missing Mooncake tested {key}")
    dependencies = lock.get("dependencies")
    if not isinstance(dependencies, dict) or set(dependencies) != {"aiohttp", "requests", "msgpack"}:
        errors.append("Mooncake dependency set differs from the locked wheel metadata")
    else:
        for name, dependency_version in dependencies.items():
            if not isinstance(dependency_version, str) or not re.fullmatch(
                r"\d+\.\d+\.\d+", dependency_version
            ):
                errors.append(f"Invalid Mooncake dependency version for {name}")
    tested = lock.get("tested")
    if not isinstance(tested, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", tested):
        errors.append("Missing Mooncake test date")
    return errors


def main():
    errors = repository_errors()
    runtime_lock = json.loads(Path("src/vllm_cdna2/data/runtime.lock.json").read_text())
    image = runtime_lock["stock_image"]
    try:
        mooncake_lock = json.loads(Path("src/vllm_cdna2/data/mooncake.lock.json").read_text())
    except (OSError, json.JSONDecodeError):
        errors.append("Missing or malformed Mooncake lock")
    else:
        errors.extend(mooncake_lock_errors(mooncake_lock, runtime_lock))
    version_match = re.search(r'(?m)^version\s*=\s*"([^"]+)"', Path("pyproject.toml").read_text())
    version = version_match.group(1) if version_match else ""
    errors.extend(
        recipe_errors(
            Path("deploy/docker/Dockerfile").read_text(),
            Path("deploy/apptainer/apptainer.def").read_text(),
            Path("scripts/build-container.sh").read_text(),
            image,
            version,
        )
    )
    if errors:
        sys.exit("\n".join(errors))


if __name__ == "__main__":
    main()
