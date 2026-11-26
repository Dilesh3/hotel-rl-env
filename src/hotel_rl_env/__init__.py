"""Hotel management simulation environment for evaluating (and later training) LLM agents."""


def main() -> None:
    """Console entry point (`hotel-rl-env`): see `hotel_rl_env.cli`."""
    from hotel_rl_env.cli import main as cli_main

    raise SystemExit(cli_main())
