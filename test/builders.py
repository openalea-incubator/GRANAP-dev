"""Helpers shared by the tests."""


def without_air_spaces(data):
    """``data`` without its aerenchyma and intercellular-space blocks (a missing
    tissue is not built).  They are made last, after every other tissue, and take
    about half the build time of a root, so a test that does not look at them
    leaves them out.  Returns ``data``."""
    return data.remove_param("aerenchyma").remove_param("inter_cellular_spaces")
