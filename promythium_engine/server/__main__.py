"""Entry point: `python -m promythium_engine.server`.

Configuration: ENGINE_CONFIG_FILE (a YAML mapping of EngineConfig sections)
first, then ENGINE_<SECTION>_<KEY> variables on top. Unknown sections and keys
fail at startup rather than extract an archive under a typo'd setting.
ENGINE_TOKEN, when set, is required on every mutating route.
"""
import os
from dataclasses import fields

from ..config import EngineConfig


def _coerce(value: str):
    low = value.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("null", "none", ""):
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def config_from_env(environ=os.environ) -> EngineConfig:
    data: dict[str, dict] = {}
    path = environ.get("ENGINE_CONFIG_FILE")
    if path:
        import yaml
        loaded = yaml.safe_load(open(path)) or {}
        # a bare `transcription:` heading parses as None, and setdefault
        # would then hand that None back instead of a dict to override into
        data = {k: (v or {}) for k, v in loaded.items()}
    sections = {f.name: f.default_factory() for f in fields(EngineConfig)}
    for name, defaults in sections.items():
        prefix = f"ENGINE_{name.upper()}_"
        for var, raw in environ.items():
            if not var.startswith(prefix):
                continue
            key = var[len(prefix):].lower()
            known = {f.name for f in fields(defaults)}
            if key not in known:
                raise ValueError(f"{var}: no key '{key}' in engine config "
                                 f"'{name}'. Known: {', '.join(sorted(known))}")
            data.setdefault(name, {})[key] = _coerce(raw)
    return EngineConfig.from_mapping(data)


def _flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() not in (
        "", "0", "false", "no", "off")


def main():
    import uvicorn

    from ..core import Engine
    from .app import create_app

    # One engine spreads each job over every GPU it can see; ENGINE_CONCURRENCY
    # is jobs in flight sharing it, default 1 since one job already uses the
    # whole machine.
    app = create_app(
        Engine(config_from_env()),
        concurrency=int(os.environ.get("ENGINE_CONCURRENCY", "1")),
        scratch_root=os.environ.get("ENGINE_WORKSPACE", "scratch"),
        token=os.environ.get("ENGINE_TOKEN", ""),
        keep_finished=int(os.environ.get("ENGINE_KEEP_FINISHED", "32")),
        # Both default to keeping everything: an engine that silently discards
        # a result is worse than a full disk you can see.
        result_ttl_s=float(os.environ.get("ENGINE_RESULT_TTL_S", "0")),
        evict_on_collect=_flag("ENGINE_EVICT_ON_COLLECT"))
    # uvicorn's own format carries no time, and this log is the only record of
    # what the engine did.
    log_config = dict(uvicorn.config.LOGGING_CONFIG)
    for f in log_config["formatters"].values():
        f["fmt"] = "%(asctime)s " + f["fmt"]
        f["datefmt"] = "%Y-%m-%dT%H:%M:%S%z"
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"),
                port=int(os.environ.get("PORT", "8600")), log_config=log_config)


if __name__ == "__main__":
    main()
