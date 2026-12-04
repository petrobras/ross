# -*- coding: utf-8 -*-
"""Loading code that other packages declare through entry points.

What an installed package runs at import time is not the interface's code, and
it can fail in any way at all: an import that does not resolve, a name that does
not exist, a check of its own. One package that fails must not keep the
interface from opening, so each entry point is loaded on its own, and one that
fails is left out with the reason in the log.

No Flask here: what is done with what loads is the caller's (api/extensions.py).
"""

import logging
from importlib.metadata import entry_points

# The same logger the transport layer configures (api/errors.py), reached by name.
logger = logging.getLogger("ross_interface")


def load_entry_points(group, check):
    """Load every entry point of `group` and pass what it names to `check`.

    `check(loaded, origin)` returns what is kept or raises. An entry point that
    fails to load, or that `check` refuses, is logged and left out.
    """
    kept = []
    for entry in entry_points(group=group):
        origin = "Entry point %s of group %s" % (entry.name, group)
        try:
            kept.append(check(entry.load(), origin))
        except Exception:
            logger.exception("%s was left out.", origin)
    return kept
