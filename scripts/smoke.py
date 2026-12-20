"""CPU smoke by default. Use --gpu only on an explicitly authorised host."""

import argparse
import json

from vllm_cdna2 import plugin, runtime


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    if args.gpu:
        plugin.register()
        print(json.dumps(plugin.probe()))
    else:
        print(json.dumps({"runtime": runtime.runtime(), "profile": runtime.profile()._asdict()}))


if __name__ == "__main__":
    main()
