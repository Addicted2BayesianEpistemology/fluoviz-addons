"""FluoViz add-on: removals across a treatment step and dose series of activated carbon with apparent isotherms.  See SPEC.md.

``register(api)`` only wires things up.  The add-on needs nothing but numpy and scipy, which FluoViz already has.
"""
from __future__ import annotations

__version__ = "1.0.0"


def register(api) -> None:
    """Routes (``/api/addon/treatment/...``) and the two result kinds."""
    from fluoviz_addon_common.kinds import declare_heavy

    from .server.common import DOSES, REMOVALS
    from .server.router import router

    declare_heavy(api, {"treatment-doses-run"}, "dose series")
    api.add_router(router)
    api.add_result_kind(REMOVALS, "removal table", saveable=False)
    api.add_result_kind(DOSES, "dose series", saveable=False)
    api.log.info("treatment add-on %s registered", __version__)
