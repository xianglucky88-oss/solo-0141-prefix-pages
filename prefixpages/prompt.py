"""Domain alias module for continuous prompt adaptation."""

from .adapter import *  # noqa: F401,F403
from .adapter import (  # noqa: F401
    AdapterArtifact,
    AdaptedRuntime,
    BaseIdentityMismatch,
    CalibrationCondition,
    CalibrationRequest,
    CalibrationResult,
    CalibrationSpec,
    DeployedAdapter,
    SlotSpec,
    VirtualSlot,
    calibrate,
    calibrate_slots,
    load_adapter,
)
