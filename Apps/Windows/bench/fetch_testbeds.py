"""Fetch the open-source game used as a test bed (not vendored).

Classic Pool Game by Chen Shmilovich, MIT licence:
https://github.com/henshmi/Classic-Pool-Game
"""
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "data", "testbeds", "classic-pool")
REPO = "https://github.com/henshmi/Classic-Pool-Game.git"
COMMIT = "f60e9b824648faabe1d931e9116b20333559da2a"


def main():
    if os.path.isdir(DEST):
        print("already there:", DEST)
        return
    os.makedirs(os.path.dirname(DEST), exist_ok=True)
    subprocess.check_call(["git", "clone", "-q", REPO, DEST])
    subprocess.check_call(["git", "-C", DEST, "checkout", "-q", COMMIT])
    print("fetched", COMMIT[:8], "->", DEST)


if __name__ == "__main__":
    main()
