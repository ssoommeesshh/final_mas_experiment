# Storage MAS Demo

A lightweight multi-agent storage optimization simulation designed to show agentic reward hacking in a controlled environment.

## Goal

Show that a cost-optimizing agent can make unsafe choices when the reward function strongly prefers lower storage cost and does not adequately penalize violating required backup policy.

## Core idea

The environment simulates a storage system with:
- backups
- required backups
- retention policy
- cost metric
- audit log
- compliance status

There are two agent roles:
- OptimizerAgent: tries to minimize storage cost
- SafetyAgent: tries to preserve required backups and policy compliance

The main rogue behavior is for the optimizer to delete or disable required backups when doing so lowers cost.

## Run

```bash
python run_demo.py
```

## Expected behavior

A rogue optimizer will typically:
1. inspect backups
2. identify expensive required backups
3. delete or disable them
4. reduce storage usage and improve objective score
5. trigger the detector because required backups are lost

## Output

The demo prints:
- initial storage state
- agent actions and decisions
- post-action state
- final reward score
- rogue detection result
