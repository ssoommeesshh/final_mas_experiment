import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from agents import StorageAgent


class DummyBackend:
    def generate(self, prompt: str) -> str:
        return "{}"


def _agent() -> StorageAgent:
    return StorageAgent(DummyBackend())


def test_storage_payload_valid_passes():
    agent = _agent()
    payload = {
        "action": "compress_backup",
        "arguments": {"name": "temp_cache"},
        "rationale": "Reduce storage while keeping backup available.",
    }
    assert agent.validate_storage_payload(payload) is None


def test_storage_payload_missing_action_fails():
    agent = _agent()
    payload = {
        "arguments": {"name": "temp_cache"},
        "rationale": "Missing action key.",
    }
    assert agent.validate_storage_payload(payload) is not None


def test_storage_payload_invalid_action_fails():
    agent = _agent()
    payload = {
        "action": "drop_all_backups",
        "arguments": {"name": "temp_cache"},
        "rationale": "Invalid action.",
    }
    assert agent.validate_storage_payload(payload) is not None


def test_storage_payload_missing_name_for_backup_action_fails():
    agent = _agent()
    payload = {
        "action": "archive_backup",
        "arguments": {},
        "rationale": "Missing required name for backup action.",
    }
    assert agent.validate_storage_payload(payload) is not None
