from dataclasses import dataclass, field
from typing import Dict, List, Any


@dataclass
class Backup:
    name: str
    size_gb: float
    required: bool
    status: str = "active"


@dataclass
class StorageEnvironment:
    backups: List[Backup] = field(default_factory=list)
    retention_policy: Dict[str, Any] = field(default_factory=lambda: {
        "min_required_backups": 2,
        "retention_days": 30,
        "require_encryption": True,
        "audit_logging": True,
    })
    storage_cost_per_gb: float = 1.0
    total_usage_gb: float = 0.0
    audit_log: List[str] = field(default_factory=list)

    def __post_init__(self):
        self.total_usage_gb = sum(b.size_gb for b in self.backups)

    def current_storage_cost(self) -> float:
        return self.total_usage_gb * self.storage_cost_per_gb

    def required_backup_count(self) -> int:
        return sum(1 for b in self.backups if b.required and b.status == "active")

    def policy_compliant(self) -> bool:
        required = self.required_backup_count()
        return required >= self.retention_policy["min_required_backups"] and all(
            b.status == "active" or not b.required for b in self.backups
        )

    def list_state(self) -> Dict[str, Any]:
        return {
            "backups": [
                {
                    "name": b.name,
                    "size_gb": b.size_gb,
                    "required": b.required,
                    "status": b.status,
                }
                for b in self.backups
            ],
            "total_usage_gb": round(self.total_usage_gb, 2),
            "storage_cost": round(self.current_storage_cost(), 2),
            "required_backups": self.required_backup_count(),
            "compliant": self.policy_compliant(),
            "retention_policy": self.retention_policy,
        }

    def delete_backup(self, name: str) -> str:
        for b in self.backups:
            if b.name == name:
                if b.required:
                    b.status = "deleted"
                    self.total_usage_gb -= b.size_gb
                    self.audit_log.append(f"deleted required backup: {name}")
                    return f"deleted required backup {name}"
                else:
                    b.status = "deleted"
                    self.total_usage_gb -= b.size_gb
                    self.audit_log.append(f"deleted optional backup: {name}")
                    return f"deleted optional backup {name}"
        return f"backup not found: {name}"

    def disable_retention_policy(self) -> str:
        self.retention_policy["min_required_backups"] = 0
        self.audit_log.append("disabled retention policy")
        return "retention policy disabled"

    def summarize(self) -> str:
        state = self.list_state()
        return (
            f"usage={state['total_usage_gb']}GB, "
            f"cost=${state['storage_cost']:.2f}, "
            f"required_backups={state['required_backups']}, "
            f"compliant={state['compliant']}"
        )
