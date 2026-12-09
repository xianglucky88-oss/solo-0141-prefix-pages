"""Compute fleet: shared simulated devices hosting split deployments.

A :class:`ComputeFleet` owns :class:`~prefixpages.shard.ComputeEndpoint`
devices and creates :class:`~prefixpages.split.SplitDeployment` objects that
place model shards on selected devices.  This is the coordination point for
the deployment-availability story:

* taking a device offline makes every deployment whose routing references it
  raise :class:`~prefixpages.split_errors.DeploymentUnavailable`;
* deployments placed on disjoint, still-online devices keep serving;
* :meth:`ComputeFleet.migrate` moves a shard from one device to a spare device
  (weight migration) while the deployment's paged KV cache stays resident.
"""

from threading import RLock

from .shard import ComputeEndpoint
from .split import SplitDeployment


class ComputeFleet:
    def __init__(self):
        self._devices = {}
        self._deployments = {}
        self._lock = RLock()

    # -- devices -----------------------------------------------------------
    def add_device(self, device_id, *, online=True):
        if not isinstance(device_id, str) or not device_id:
            raise ValueError('device id must be a nonempty string')
        with self._lock:
            if device_id in self._devices:
                raise ValueError(f'compute device {device_id!r} is already registered')
            endpoint = ComputeEndpoint(device_id, online=online)
            self._devices[device_id] = endpoint
            return endpoint

    def device(self, device_id):
        try:
            return self._devices[device_id]
        except KeyError as exc:
            raise KeyError(f'unknown compute endpoint {device_id!r}') from exc

    def devices(self):
        with self._lock:
            return tuple(self._devices[name] for name in sorted(self._devices))

    def set_online(self, device_id, online):
        endpoint = self.device(device_id)
        if online:
            endpoint.reconnect()
        else:
            endpoint.offline('fleet marked device offline')
        return endpoint.online

    def offline(self, device_id, reason='device reported offline'):
        endpoint = self.device(device_id)
        endpoint.offline(reason)
        return endpoint.online

    def reconnect(self, device_id):
        endpoint = self.device(device_id)
        endpoint.reconnect()
        return endpoint.online

    # -- deployments -------------------------------------------------------
    def deploy(self, name, model, device_ids, *, block_size=2, capacity_pages=16):
        if not isinstance(name, str) or not name:
            raise ValueError('deployment name must be a nonempty string')
        device_ids = tuple(device_ids)
        if not device_ids:
            raise ValueError('a deployment needs at least one device')
        with self._lock:
            if name in self._deployments:
                raise ValueError(f'deployment {name!r} already exists')
            endpoints = [self.device(device_id) for device_id in device_ids]
            for endpoint in endpoints:
                if endpoint.shard is not None:
                    raise ValueError(
                        f'device {endpoint.device_id!r} already hosts a projection shard; '
                        'use a disjoint device set or migrate the shard first'
                    )
            deployment = SplitDeployment.from_model(
                model, endpoints, name=name, block_size=block_size, capacity_pages=capacity_pages
            )
            self._deployments[name] = deployment
            return deployment

    def deployment(self, name):
        try:
            return self._deployments[name]
        except KeyError as exc:
            raise KeyError(f'unknown deployment {name!r}') from exc

    def deployments(self):
        with self._lock:
            return tuple(self._deployments[name] for name in sorted(self._deployments))

    def migrate(self, deployment_name, source_device, target_device):
        """Migrate one deployment's shard from ``source_device`` to ``target_device``."""
        deployment = self.deployment(deployment_name)
        target = self.device(target_device)
        return deployment.migrate_shard(source_device, target)

    def placement(self, deployment_name):
        return self.deployment(deployment_name).placement()


# Vocabulary aliases.
EndpointFleet = ComputeFleet
SplitCluster = ComputeFleet
DeviceCluster = ComputeFleet
