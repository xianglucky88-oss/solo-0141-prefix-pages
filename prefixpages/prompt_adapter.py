"""Alias for :mod:`prefixpages.continuous` prompt-adapter API."""

from .adapter import *  # noqa: F401,F403
from .adapter import (  # noqa: F401
    AdapterArtifact,
    AdaptedRuntime,
    BaseIdentityMismatch,
    CalibrationCondition,
    CalibrationResult,
    CalibrationSpec,
    DeployedAdapter,
    load_adapter,
    calibrate,
    calibrate_slots,
)
