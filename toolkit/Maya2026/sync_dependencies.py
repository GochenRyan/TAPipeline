"""Install pinned wheels into Maya's private module path only when needed."""

from importlib.metadata import distributions
from pathlib import Path
import subprocess
import sys


def sync():
    toolkit = Path(__file__).resolve().parent
    target = toolkit / "python" / "3.11"
    requirements = toolkit / "requirements.txt"
    installed = {dist.metadata["Name"].lower(): dist.version
                 for dist in distributions(path=[str(target)])}
    pending = []
    for line in requirements.read_text(encoding="utf-8").splitlines():
        spec = line.partition("#")[0].strip()
        if not spec:
            continue
        name, sep, version = spec.partition("==")
        if not sep or installed.get(name.strip().lower()) != version.strip():
            pending.append(spec)
    if pending:
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-index",
                        "--find-links", str(toolkit / "wheels"), "--no-deps", "--upgrade",
                        "--target", str(target), *pending], check=True)


if __name__ == "__main__":
    sync()
