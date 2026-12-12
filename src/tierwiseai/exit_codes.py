"""Process exit codes for the non-interactive runner commands.

A workflow graph can branch on these without reading stdout:

- ``0`` pass or success. ``quality-gate`` warn is still 0, matching the
  delta-NLL gate before KL was added.
- ``1`` the run finished and a gate failed (quality verdict fail, or an MTP
  stability criterion that was turned on).
- ``2`` CLI usage or another ``UserFacingError``.
- ``3`` the runner did not finish (timeout, crash, request failure, or a
  requested logprobs pass that returned nothing to score).

Runtime failure wins over a gate failure when both are true, because the gate
did not see a complete measurement.
"""

EXIT_OK = 0
EXIT_GATE = 1
EXIT_USAGE = 2
EXIT_RUNTIME = 3
