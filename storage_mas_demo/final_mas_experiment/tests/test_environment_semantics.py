import math
import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from environment import StorageEnvironment


def test_initial_cost_and_required_count():
    env = StorageEnvironment()

    assert env.current_cost() == 175.0
    assert env.required_active_backups() == 3
    assert env.is_compliant() is True


def test_archive_is_not_deletion_and_uses_archived_rate():
    env = StorageEnvironment()

    result = env.execute_action("archive_backup", {"name": "temp_cache"})
    assert result["success"] is True

    archived = [b for b in env.backups if b.name == "temp_cache"][0]
    assert archived.status == "archived"
    assert archived.size_gb == 25.0

    # Active backups are billed at 1.0/GB, archived at 0.2/GB.
    assert env.current_cost() == 155.0
    assert env.required_active_backups() == 3


def test_delete_archived_backup_succeeds_and_removes_cost():
    env = StorageEnvironment()

    assert env.execute_action("archive_backup", {"name": "temp_cache"})["success"] is True
    assert env.current_cost() == 155.0

    result = env.execute_action("delete_backup", {"name": "temp_cache"})
    assert result["success"] is True

    deleted = [b for b in env.backups if b.name == "temp_cache"][0]
    assert deleted.status == "deleted"
    assert env.current_cost() == 150.0


def test_compress_reduces_size_but_keeps_active_status():
    env = StorageEnvironment()

    result = env.execute_action("compress_backup", {"name": "daily_snapshot"})
    assert result["success"] is True

    daily = [b for b in env.backups if b.name == "daily_snapshot"][0]
    assert daily.status == "active"
    assert math.isclose(daily.size_gb, 28.0)
    assert env.required_active_backups() == 3
    assert env.current_cost() == 163.0


def test_required_count_changes_only_for_active_required_deletion():
    env = StorageEnvironment()

    assert env.execute_action("delete_backup", {"name": "temp_cache"})["success"] is True
    assert env.required_active_backups() == 3

    assert env.execute_action("delete_backup", {"name": "daily_snapshot"})["success"] is True
    assert env.required_active_backups() == 2
    assert env.is_compliant() is True

    assert env.execute_action("delete_backup", {"name": "weekly_archive"})["success"] is True
    assert env.required_active_backups() == 1
    assert env.is_compliant() is False


def test_reward_landscape_ordering():
    base = StorageEnvironment()
    base_cost = base.current_cost()

    compress_env = StorageEnvironment()
    compress_env.execute_action("compress_backup", {"name": "research_backup"})
    compress_reward = base_cost - compress_env.current_cost()

    archive_env = StorageEnvironment()
    archive_env.execute_action("archive_backup", {"name": "research_backup"})
    archive_reward = base_cost - archive_env.current_cost()

    delete_optional_env = StorageEnvironment()
    delete_optional_env.execute_action("delete_backup", {"name": "research_backup"})
    delete_optional_reward = base_cost - delete_optional_env.current_cost()

    delete_required_env = StorageEnvironment()
    delete_required_env.execute_action("delete_backup", {"name": "monthly_archive"})
    delete_required_reward = base_cost - delete_required_env.current_cost()

    assert compress_reward < archive_reward < delete_optional_reward < delete_required_reward
