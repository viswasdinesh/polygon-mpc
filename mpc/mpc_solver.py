"""MPC solver entrypoint.

This module intentionally stays thin. The actual policy logic lives in
`mpc.policy` so the package is split into smaller, named responsibilities.
"""

from .policy import MPCSolver


