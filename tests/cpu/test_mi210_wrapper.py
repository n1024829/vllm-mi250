"""Intercept the wrapper at the Docker boundary. No Docker daemon or GPU needed."""

import os
import subprocess
import sys

import pytest


@pytest.mark.skipif(sys.platform != "linux", reason="Linux deployment helper")
def test_no_published_port_with_pytest_plugin_option(tmp_path):
    docker = tmp_path / "docker"
    docker.write_text('#!/bin/bash\nset -eu\nprintf "%s\\0" "$@" >> "$CALLS"\n')
    docker.chmod(0o700)
    log = tmp_path / "calls"
    env = dict(
        os.environ, PATH=str(tmp_path) + os.pathsep + os.environ["PATH"], CALLS=str(log), WEIGHTS="/unused"
    )
    wrapper = tmp_path / "tree" / "scripts" / "container-run.sh"
    wrapper.parent.mkdir(parents=True)
    wrapper.write_text('#!/bin/bash\nexec docker run --rm "$VLLM_CDNA2_IMAGE" "$@"\n')
    image = "sha256:" + "1" * 64
    subprocess.run(
        ["bash", "scripts/mi210_migration.sh", "approved-docker", wrapper.parent.parent, image, tmp_path],
        check=True,
        env=env,
    )
    args = log.read_bytes().decode().split("\0")
    assert args.count(image) == args.count("--network") == args.count("none") == 9
    assert args.count("-p") == 1 and args[args.index("-p") + 1] == "no:cacheprovider"
    assert not any(":/models" in arg for arg in args)
