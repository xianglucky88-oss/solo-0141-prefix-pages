"""Error types for projection-weight split deployment.

The split deployment simulates a fleet of compute endpoints (devices).  Each
endpoint loads only its own :class:`~prefixpages.shard.ProjectionShard` of the
model's projection matrices.  When a required endpoint is offline the
deployment that depends on it raises :class:`DeploymentUnavailable` so callers
can distinguish a temporary capacity/availability problem from a bad request.
"""


class SplitDeploymentError(RuntimeError):
    """Base class for split-projection deployment failures."""


class ShardOwnershipError(SplitDeploymentError):
    """A projection row was requested from an endpoint that does not hold it."""


class EndpointOfflineError(SplitDeploymentError):
    """A compute endpoint received a request while it is offline."""

    def __init__(self, endpoint_id, reason='offline'):
        self.endpoint_id = endpoint_id
        self.reason = reason
        super().__init__(
            f'compute endpoint {endpoint_id!r} is offline ({reason}); '
            'its projection shard cannot be served'
        )


# Convenience aliases for callers that prefer the "unavailable" vocabulary.
EndpointUnavailable = EndpointOfflineError
DeviceOfflineError = EndpointOfflineError


class DeploymentUnavailable(SplitDeploymentError):
    """A split deployment cannot serve because required endpoint(s) are down.

    The exception carries the deployment name and the tuple of offline endpoint
    ids so that monitoring and retry logic can report the affected devices
    explicitly (the message also states the service is temporarily
    unavailable / 暂不可用).
    """

    def __init__(self, deployment, offline_endpoints):
        self.deployment = deployment
        self.offline_endpoints = tuple(offline_endpoints)
        ids = ', '.join(self.offline_endpoints) or '<none>'
        super().__init__(
            f'deployment {deployment!r} is temporarily unavailable (暂不可用): '
            f'compute endpoint(s) offline: {ids}'
        )


SplitDeploymentUnavailable = DeploymentUnavailable
ServiceUnavailable = DeploymentUnavailable
