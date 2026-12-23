"""Build the viewer with the current forecast and publish it to GitHub Pages.

The site is pushed as ONE fresh commit on the `gh-pages` branch each time, so the repository does not
grow by a forecast's worth of images every day. Run from anywhere: python scripts/publish_site.py
"""
import json
import os
import shutil
import stat
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "soaring-site"
# Not ours to republish (RASP values) or not needed by visitors (growing archive of past runs)
LEAVE_OUT = ["archive", "rasp_uk2_comparison.json", "metar_scorecard.json"]


def run(args, cwd):
    subprocess.run(args, cwd=cwd, check=True)


def git_value(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def main():
    remote = git_value("remote", "get-url", "origin")
    name = remote.rstrip("/").removesuffix(".git").rsplit("/", 1)[-1]
    stamp = json.loads((ROOT / "public/soaring_data/forecast_meta.json").read_text(encoding="utf-8"))["generated_utc"]

    run(["npx.cmd" if os.name == "nt" else "npx", "vite", "build", f"--base=/{name}/", "--outDir", str(OUT), "--emptyOutDir"], ROOT)
    for item in LEAVE_OUT:
        path = OUT / "soaring_data" / item
        shutil.rmtree(path) if path.is_dir() else path.unlink(missing_ok=True)
    (OUT / ".nojekyll").write_text("")

    # Start from an empty history every time. The build step keeps an existing .git folder,
    # and git's object files are read-only on Windows, so clear that flag while deleting.
    def writable(func, path, _):
        os.chmod(path, stat.S_IWRITE)
        func(path)
    if (OUT / ".git").exists():
        shutil.rmtree(OUT / ".git", onerror=writable)
    run(["git", "init", "-q", "-b", "gh-pages"], OUT)
    run(["git", "-c", "core.autocrlf=false", "add", "-A"], OUT)
    run(["git", "-c", f"user.name={git_value('config', 'user.name')}", "-c", f"user.email={git_value('config', 'user.email')}",
         "commit", "-q", "-m", f"Forecast made {stamp}"], OUT)
    run(["git", "push", "-q", "-f", remote, "gh-pages"], OUT)
    print(f"Published forecast made {stamp}")


if __name__ == "__main__":
    main()
