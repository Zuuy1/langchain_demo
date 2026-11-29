import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

PACKAGES = (
    "langchain",
    "langchain-core",
    "langchain-deepseek",
    "langchain-openai",
    "langgraph",
    "langchain-chroma",
    "langchain-text-splitters",
    "chromadb",
    "beautifulsoup4",
    "httpx",
    "numpy",
    "requests",
    "fastapi",
    "uvicorn",
    "openai",
    "pydantic",
)


def main() -> int:
    expected_prefix = (Path(__file__).resolve().parents[1] / ".venv").resolve()
    actual_prefix = Path(sys.prefix).resolve()

    print(f"Python: {sys.version.split()[0]}")
    print(f"Interpreter: {sys.executable}")
    print(f"Virtual environment: {actual_prefix}")

    if sys.version_info[:2] != (3, 12):
        print("ERROR: Python 3.12 is required.")
        return 1

    if actual_prefix != expected_prefix:
        print(f"ERROR: Expected the project environment at {expected_prefix}.")
        return 1

    missing = []
    for package in PACKAGES:
        try:
            print(f"{package}: {version(package)}")
        except PackageNotFoundError:
            missing.append(package)

    if missing:
        print(f"ERROR: Missing packages: {', '.join(missing)}")
        return 1

    print("Environment check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

