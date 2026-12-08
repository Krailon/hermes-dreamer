"""CLI-authorized repository search tool."""


def register(ctx):
    from hermes_cli.exploration_task_turn import TOOL, available, run_granted

    ctx.register_tool(name=TOOL, toolset="verified_repository", handler=run_granted, check_fn=available, schema={
        "name": TOOL,
        "description": "Run the pinned repository task selected by the user through /explore-task.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    })
