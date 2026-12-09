"""Distributed / split-end projection deployment surface.

The library is single-process with simulated compute endpoints; this module is
an alias for :mod:`prefixpages.split_deployment` vocabulary.
"""

from .split_deployment import *  # noqa: F401,F403
from .split import SplitDeployment as DistributedProjectionDeployment
from .cluster import ComputeFleet as DistributedComputeFleet

__all__ = [
    'ProjectionShard', 'ComputeEndpoint', 'build_shards', 'balanced_groups',
    'SplitDeployment', 'SplitPrefixEngine', 'SplitTrace', 'SplitGeneration',
    'deploy_split', 'ComputeFleet',
    'SplitDeploymentError', 'DeploymentUnavailable', 'EndpointOfflineError',
    'ShardOwnershipError',
    'DistributedProjectionDeployment', 'DistributedComputeFleet',
]
