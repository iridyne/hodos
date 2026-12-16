"""Isolated multi-file git worktree workspace management for Hodos L3 deep grinding."""

from hodos.workspace.worktree import (
    checkout_detached_commit,
    commit_lane_snapshot,
    compute_workspace_tree_sha256,
    create_lane_worktree,
    init_seed_workspace,
    remove_detached_worktree,
    verify_immutable_entry,
)

__all__ = [
    "checkout_detached_commit",
    "commit_lane_snapshot",
    "compute_workspace_tree_sha256",
    "create_lane_worktree",
    "init_seed_workspace",
    "remove_detached_worktree",
    "verify_immutable_entry",
]
