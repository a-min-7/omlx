# SPDX-License-Identifier: Apache-2.0
"""The explicit override for a deliberate load that takes a shared helper (#183).

#177 refuses a caller-requested load that would take a helper node from
another model's live prefill. That is right by default, but it cannot tell an
implicit load (an inference request that happens to need the model) from a
deliberate operator swap, and a swap is exactly the case where the operator
accepts the consequence.

The override is one request header, named for the consequence it accepts:

    x-omlx-allow-helper-steal: 1

Only the exact value ``1`` is honoured. Absent, ``0``, ``true``, ``1 `` with a
trailing space and any other spelling keep the refusal: there is nothing to
agree about in a parser, and a near-miss silently taking an accelerator from a
live prefill is the failure this gate exists to prevent.
"""

from __future__ import annotations

HELPER_STEAL_HEADER = "x-omlx-allow-helper-steal"


def allow_helper_steal(value: str | None) -> bool:
    """Whether a header value asks for the override. Only the exact ``1``."""
    return value == "1"
