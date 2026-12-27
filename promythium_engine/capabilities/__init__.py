"""Default capability implementations.

Every module here defers its model imports to build time, so a process that
only plans, reports status or serves search never imports torch.
"""
