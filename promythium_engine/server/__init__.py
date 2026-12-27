"""HTTP service mode: submit a job, poll its status, fetch its result.

`callback_url` is an opt-in announcement on top of polling, never a
replacement. Every `/api` route requires ENGINE_TOKEN when one is set, reads
included (the result bundle is the whole transcript); `/healthz` stays open.
"""
