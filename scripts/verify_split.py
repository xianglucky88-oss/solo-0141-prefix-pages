"""Standalone bounded check for projection-weight split-end deployment.

Run from the repository root with:

    python3 -B -m scripts.verify_split

It executes the same ``split`` workflow registered in ``scripts.verify`` and
prints the structured observations (shard placement, per-position logit
errors, migration metric equality and offline isolation results).  Any failed
assertion propagates and makes the process exit non-zero.
"""

import json
import platform

from scripts.verify import split_workflow


def main():
    observations = split_workflow()
    print(json.dumps({
        'python': platform.python_version(),
        'system': platform.system(),
        'machine': platform.machine(),
        'workflow': 'split',
        'observations': observations,
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
