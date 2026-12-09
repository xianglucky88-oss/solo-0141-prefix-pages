"""Compatibility module for the split projection deployment API.

Canonical implementation lives in :mod:`prefixpages.split`; this module
re-exports the public surface so callers can import the feature under the
``split_deployment`` name.
"""

from .cluster import ComputeFleet
from .shard import ComputeEndpoint, ProjectionShard, balanced_groups, build_shards
from .split import (
    SplitDeployment,
    SplitGeneration,
    SplitPrefixEngine,
    SplitProjectionEngine,
    SplitTrace,
    deploy_split,
    split_infer,
)
from .split_errors import (
    DeploymentUnavailable,
    EndpointOfflineError,
    SplitDeploymentError,
    ShardOwnershipError,
)

__all__ = [
    'ProjectionShard', 'ComputeEndpoint', 'build_shards', 'balanced_groups',
    'SplitDeployment', 'SplitProjectionEngine', 'SplitPrefixEngine',
    'SplitTrace', 'SplitGeneration', 'deploy_split', 'split_infer', 'ComputeFleet',
    'SplitDeploymentError', 'DeploymentUnavailable', 'EndpointOfflineError',
    'ShardOwnershipError',
]
