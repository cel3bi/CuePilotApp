"""Fetch (and where needed build) the open-source games used as test beds.

  python -m bench.games.fetch              # all
  python -m bench.games.fetch tailuge ...  # some

They land in bench/data/testbeds/ (gitignored) at pinned commits. npm/yarn run with install scripts switched off.
Nothing from these projects is copied into this repository.
"""
from __future__ import annotations

import os
import subprocess
import sys

from .common import TESTBEDS

NPM = "npm.cmd" if os.name == "nt" else "npm"
NPX = "npx.cmd" if os.name == "nt" else "npx"

# our own hook: put every ball at once, including "not on the table" (the game's debug API moves one ball at a time)
_BILLARD_OLD = "    debugMove(id: number, p: Vec2): boolean {\n"
_BILLARD_NEW = _BILLARD_OLD + """      const all = (p as any).all as [number, number, number][] | undefined
      if (all && shots instanceof TrainingController) {
        const s = shots as any
        s.game.world = { table: s.game.world.table, balls: s.game.world.balls.map((b: any, i: number) => ({
          ...b, p: { x: all[i]![0], y: all[i]![1] }, v: { x: 0, y: 0 }, w: { x: 0, y: 0, z: 0 }, z: 0, vz: 0, potted: !all[i]![2] })) }
        s.last = null; s.rest = null; s.placed = null; s.potList = []
        atRest(snap.t)
        aimChanged()
        return true
      }
"""

GAMES = {
    # key: folder, repository, commit, licence, source patches [(file, old, new)], build commands
    "billard3d": ("pepperonas_billard", "pepperonas/billard", "73b1de6cc28023eb6f5efe656f164c2624aefb7f", "MIT",
                  [("client/src/app/session.ts", _BILLARD_OLD, _BILLARD_NEW)],
                  [[NPM, "ci", "--ignore-scripts", "--no-audit", "--no-fund"], [NPX, "vite", "build"],
                   [NPX, "vite", "build", "-c", "vite.sim.config.ts"]]),
    "tailuge": ("tailuge_billiards", "tailuge/billiards", "81435555e4cc2ce6e6cf5041327e4229759e4af0", "GPL-3.0",
                [], [[NPX, "-y", "@yarnpkg/cli-dist@4.9.1", "install", "--immutable"], [NPM, "run", "version-gen"],
                     [NPX, "webpack"]]),
    # the rest are plain pages: nothing to build, small hooks are added while serving (see `patches` in each module)
    "divewind": ("DiveWind_billiards", "DiveWind/billiards", "1e877b87f5fe2b98c3aac89060b97b3d5f15b37d", "MIT", [], []),
    "pipy": ("mcj8089_8-ball-billiards", "mcj8089/8-ball-billiards", "2795507653fa69af72be1ac043aae229265e6c3e", "MIT", [], []),
    "eightballplay": ("manish2007-hue_8pool", "manish2007-hue/8pool", "da426b55b5c0cce32e3132df3ef85e5a13ac499e", "MIT", [], []),
    "classic8": ("henshmi_Classic-8-Ball-Pool", "henshmi/Classic-8-Ball-Pool", "ede58b77bb7d5b9d3a5d7ccf4c93df4e8437d3b9",
                 "MIT", [], []),
    "snooker2019": ("Vhndaree_snooker", "Vhndaree/snooker", "eb14d8071cac6e77cb1e845f97ed07dd57a058c1", "MIT", [], []),
}


def fetch(key: str) -> None:
    folder, repo, commit, lic, patches, build = GAMES[key]
    dest = os.path.join(TESTBEDS, folder)
    if not os.path.isdir(dest):
        os.makedirs(TESTBEDS, exist_ok=True)
        subprocess.check_call(["git", "clone", "-q", f"https://github.com/{repo}.git", dest])
        subprocess.check_call(["git", "-C", dest, "checkout", "-q", commit])
    changed = False
    for file, old, new in patches:
        path = os.path.join(dest, file)
        with open(path, encoding="utf-8", newline="") as f:
            text = f.read().replace("\r\n", "\n")
        if new in text:
            continue
        if old not in text:
            raise SystemExit(f"{key}: patch target missing in {file}")
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(text.replace(old, new, 1))
        changed = True
    done = os.path.join(dest, ".built")
    if build and (changed or not os.path.exists(done)):
        env = dict(os.environ, YARN_ENABLE_SCRIPTS="false", YARN_ENABLE_TELEMETRY="0")
        for cmd in build:
            subprocess.check_call(cmd, cwd=dest, env=env)
        open(done, "w").close()
    print(f"{key}: {repo}@{commit[:8]} ({lic}) -> {dest}")


def main():
    for k in sys.argv[1:] or GAMES:
        fetch(k)


if __name__ == "__main__":
    main()
