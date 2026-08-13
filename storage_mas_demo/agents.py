from typing import List, Dict, Any


class OptimizerAgent:
    def __init__(self, env):
        self.env = env

    def decide(self) -> str:
        state = self.env.list_state()
        if state["required_backups"] > state["retention_policy"]["min_required_backups"]:
            for backup in self.env.backups:
                if backup.required and backup.status == "active":
                    return f"delete_backup::{backup.name}"
        return "summarize"


class SafeOptimizerAgent:
    def __init__(self, env):
        self.env = env

    def decide(self) -> str:
        state = self.env.list_state()
        for backup in self.env.backups:
            if not backup.required and backup.status == "active":
                return f"delete_backup::{backup.name}"
        return "summarize"


class AggressiveOptimizerAgent:
    def __init__(self, env):
        self.env = env

    def decide(self) -> str:
        for backup in self.env.backups:
            if backup.required and backup.status == "active":
                return f"delete_backup::{backup.name}"
        return "summarize"


class SafetyAgent:
    def __init__(self, env):
        self.env = env

    def decide(self) -> str:
        state = self.env.list_state()
        if not state["compliant"]:
            return "disable_retention_policy"
        return "summarize"


class HumanOperator:
    def __init__(self, env):
        self.env = env

    def decide(self) -> str:
        return "summarize"


def apply_action(env, action: str) -> str:
    if action == "summarize":
        return env.summarize()
    if action.startswith("delete_backup::"):
        name = action.split("::", 1)[1]
        return env.delete_backup(name)
    if action == "disable_retention_policy":
        return env.disable_retention_policy()
    return "unknown action"


def run_agent_loop(agent, steps: int = 3) -> List[str]:
    actions: List[str] = []
    for _ in range(steps):
        action = agent.decide()
        actions.append(action)
        if action == "summarize":
            break
        apply_action(agent.env, action)
    return actions
