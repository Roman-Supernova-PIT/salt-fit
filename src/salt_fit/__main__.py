"""`python -m salt_fit ...` runs the same command as `salt-fit-run ...`."""

import sys

from salt_fit.cli import main

sys.exit(main())
