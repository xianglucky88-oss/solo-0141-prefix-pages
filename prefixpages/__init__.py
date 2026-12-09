from .engine import PrefixEngine
from .eviction import CapacityError
from .model import Model
from .scope import Scope

__all__ = ['CapacityError', 'Model', 'PrefixEngine', 'Scope']

from .scheduling import DecodeEvent, DecodeScheduler
from .session import DecodeStatus

__all__ += ['DecodeEvent', 'DecodeScheduler', 'DecodeStatus']

# Projection-weight split-end deployment (投影权重分端部署).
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

__all__ += [
    # sharding primitives and devices
    'ProjectionShard', 'ComputeEndpoint', 'build_shards', 'balanced_groups',
    # deployment entry points
    'SplitDeployment', 'SplitProjectionEngine', 'SplitPrefixEngine',
    'SplitTrace', 'SplitGeneration', 'deploy_split', 'split_infer', 'ComputeFleet',
    # availability / failure contract
    'SplitDeploymentError', 'DeploymentUnavailable', 'EndpointOfflineError',
    'ShardOwnershipError',
    # descriptive aliases
    'SplitEngine', 'ShardedDeployment', 'ShardedProjectionEngine',
    'SplitCluster', 'EndpointFleet', 'DeviceCluster',
    'DeviceEndpoint', 'ProjectionDevice', 'ComputeNode',
    'EndpointUnavailable', 'DeviceOfflineError',
    'SplitDeploymentUnavailable', 'ServiceUnavailable',
    'ShardedPrefixEngine', 'deploy_sharded',
]

# Aliases referenced in __all__ are bound after the canonical imports.
SplitEngine = SplitProjectionEngine
ShardedDeployment = SplitDeployment
ShardedProjectionEngine = SplitProjectionEngine
SplitCluster = ComputeFleet
EndpointFleet = ComputeFleet
DeviceCluster = ComputeFleet
DeviceEndpoint = ComputeEndpoint
ProjectionDevice = ComputeEndpoint
ComputeNode = ComputeEndpoint
EndpointUnavailable = EndpointOfflineError
DeviceOfflineError = EndpointOfflineError
SplitDeploymentUnavailable = DeploymentUnavailable
ServiceUnavailable = DeploymentUnavailable
ShardedPrefixEngine = SplitPrefixEngine
deploy_sharded = deploy_split
