"""Point-in-time handling: make each value visible only once it was published.

Applies the availability rule set for each series in ``config/settings.yaml``.
Every series must pass through here before any model sees it.
"""
