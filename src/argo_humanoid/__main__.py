"""Allow running the CLI via ``python -m argo_humanoid``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
