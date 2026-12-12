"""CLI-authorized repository search tool."""

from hermes_cli.exploration_task_turn import register_verified_repository_tool


def register(ctx):
    register_verified_repository_tool(ctx)
