"""Claim one GitHub issue as the signed-in contributor when work starts."""

import argparse
import json
import subprocess


def api(*args):
    return json.loads(subprocess.check_output(["gh", "api", *args]))


def start(number):
    if number < 1:
        raise SystemExit("Use a positive issue number.")
    path = f"repos/{{owner}}/{{repo}}/issues/{number}"
    login = api("user")["login"]

    def read_claim():
        issue = api(path)
        if "pull_request" in issue or issue["state"] != "open":
            raise SystemExit(f"#{number} must be an open issue.")
        owners = [user["login"] for user in issue["assignees"]]
        if owners and owners != [login]:
            raise SystemExit(f"#{number} assigned to {', '.join(owners)}. Resolve the overlap first.")
        return bool(owners)

    if not read_claim():
        # Add only our login. Replacing the list could erase a concurrent claim.
        api(f"{path}/assignees", "--method", "POST", "--raw-field", f"assignees[]={login}")
        if not read_claim():
            raise SystemExit(f"Assignment of #{number} to {login} was not confirmed. Check permissions.")
    print(f"#{number} is assigned to {login}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", type=int, help="issue number in the current GitHub repository")
    try:
        start(parser.parse_args().number)
    except FileNotFoundError:
        parser.exit(1, "Install GitHub CLI (gh) or claim the issue on GitHub.\n")
    except subprocess.CalledProcessError:
        parser.exit(1, "GitHub request failed. Verify the issue on GitHub before starting.\n")
