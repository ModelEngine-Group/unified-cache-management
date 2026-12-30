"""Separate scheduling options before the shared dynamic backend validation."""

import copy
from functools import wraps


def apply():
    from sglang.srt import server_args

    original = server_args.ServerArgs.from_cli_args.__func__
    if getattr(original, "_ucm_prefetch_options", False) is True:
        return
    add_args = server_args.add_cli_args_from_dataclass

    @wraps(add_args)
    def add_cli_args(parser, cls, *args, **kwargs):
        add_args(parser, cls, *args, **kwargs)
        if cls is server_args.ServerArgs:
            action = parser._option_string_actions[
                "--unified-cache-external-linker-config"
            ]
            action.help += (
                " load_mode: layer_wise (default) or prefetch (PP=1)."
                " prefetch_policy: best_effort, wait_complete, or timeout (default)."
            )

    @wraps(original)
    def from_cli_args(cls, args):
        config = getattr(args, "unified_cache_external_linker_config", None)
        if not isinstance(config, dict):
            return original(cls, args)
        backend = config.copy()
        mode = backend.pop("load_mode", "layer_wise")
        policy = backend.pop("prefetch_policy", "timeout")
        if mode not in ("layer_wise", "prefetch"):
            raise ValueError(f"Invalid linker load_mode: {mode!r}.")
        if policy not in ("best_effort", "wait_complete", "timeout"):
            raise ValueError(f"Invalid linker prefetch_policy: {policy!r}.")

        args = copy.copy(args)
        args.unified_cache_external_linker_config = backend
        result = original(cls, args)
        result._ucm_linker_load_options = (mode, policy)
        return result

    from_cli_args._ucm_prefetch_options = True
    server_args.add_cli_args_from_dataclass = add_cli_args
    server_args.ServerArgs.from_cli_args = classmethod(from_cli_args)
