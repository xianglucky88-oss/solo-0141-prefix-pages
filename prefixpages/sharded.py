"""Sharded projection deployment alias module."""

from .split_deployment import *  # noqa: F401,F403
from .split import SplitDeployment as ShardedProjectionDeployment
from .shard import ComputeEndpoint as ShardedEndpoint

__all__ = [
    'ProjectionShard', 'ComputeEndpoint', 'ShardedEndpoint',
    'build_shards', 'balanced_groups',
    'SplitDeployment', 'ShardedProjectionDeployment', 'SplitPrefixEngine',
    'SplitTrace', 'SplitGeneration', 'deploy_split', 'ComputeFleet',
    'SplitDeploymentError', 'DeploymentUnavailable', 'EndpointOfflineError',
    'ShardOwnershipError',
]
