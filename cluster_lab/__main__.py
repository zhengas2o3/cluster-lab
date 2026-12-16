"""Allow ``python -m cluster_lab`` as an alias for the ``cluster-lab`` command."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
