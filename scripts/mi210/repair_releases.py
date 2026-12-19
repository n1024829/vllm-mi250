"""Rebuild the two Mini controllers on the exact December 18 private-free releases."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

from cdna2.io import sha, save
from cdna2.models import ROOT
from scripts import mini_study_package as package, mini100_study
from scripts.dspark_pair import require

BASE = {
    "qual": ("mini-study.zip", "355a5079537a8f1f364befb8a4abf9f5c19def05ebc44b2c45e6d9c2f824b967",
             ("mini_study_driver", "mini_dspark_bench", "mini_prob_screen", "mini_study_device")),
    "decode": ("mini100.zip", "36139cd6199e8eb1058362631afca4a9989eda0b52fa271a5d1ecd261fcecd6d",
               ("mini_study_device", "mini100_study", "mini100_dry", "mini100_profile/cohort")),
}


def rebuild(label, archive, output, inputs):
    name, checksum, edits = BASE[label]
    require(sha(archive) == checksum, "Wrong base archive")
    with ZipFile(archive) as z:
        files = {k: z.read(k) for k in z.namelist() if k != "SHA256SUMS"}
    for part in edits:
        key = f"scripts/{part}.py"
        data = (ROOT/key).read_text(encoding="utf8")
        if label == "qual" and part == "mini_study_device":
            data = files[key].decode()
            anchor = "    if diagnostic is not None:"
            require(data.count(anchor) == 1, "Changed qualification entry point")
            data = data.replace(anchor, '''    if diagnostic == "probabilistic-screen":
        from scripts.mini_prob_screen import screen
        return screen(driver, out, end, plan, manifest)
''' + anchor)
        if part == "mini_dspark_bench":
            # Retain the qualified controller's support for either BF16 finalist.
            needle = 'settings["target"] == "bf16" and settings["sampler"] == "greedy"'
            both = 'settings["target"] == "bf16" and settings["sampler"] in ("greedy", "probabilistic")'
            require(data.count(needle) == 1 and both.encode() in files[key], "Review long admission")
            data = data.replace(needle, both)
        compile(data, key, "exec")
        files[key] = data.encode()
    directory = output/label
    receipt = package.write_archive(directory, json.loads(files["plan.json"]), files.items(), filename=name)
    destination = output/(label+"-test")
    if label == "qual":
        package.rehearse_archive(directory, destination, inputs, receipt["archive"])
        subprocess.run([sys.executable, "-B", "-m", "scripts.mini_prob_screen", receipt["manifest"],
                        str(inputs.resolve()), str((destination/"screen").resolve())],
                       cwd=destination/"checkout", check=True)
    else:
        mini100_study.rehearse(directory, inputs, destination, receipt["archive"])
    save(directory/"rehearsal.json", dict(receipt, base=checksum, edited=edits, device_execution=False))
    print(label, receipt, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label", choices=BASE)
    for arg in ("archive", "out", "inputs"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    rebuild(args.label, args.archive, args.out, args.inputs)
