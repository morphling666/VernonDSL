"""Public facade for VernonDSL type inference and helper monomorphization.

Composes the shared SSA core (`inference_core.py`) with the target-specific mixins:
  - `DeviceInference` (`inference_device.py`): GPU kernels, graphics shaders, storage/resource/sync effects.
  - `HostInference` (`inference_host.py`): HostLang containers, places, Optional narrowing, TensorStorage.
"""

from __future__ import annotations

import ast

from .inference_core import CoreInference, Error, ParseInterface, ParseType
from .inference_device import DeviceInferenceMixin
from .inference_host import HostInferenceMixin


class DeviceInference(DeviceInferenceMixin, CoreInference):
    """GPU / Device inference engine."""

    host: bool = False


class HostInference(HostInferenceMixin, CoreInference):
    """HostLang inference engine."""

    host: bool = True


def infer_and_monomorphize_helpers(
    module: ast.Module,
    parse_type: ParseType,
    parse_interface: ParseInterface,
    error: Error,
    enabled_features: tuple[str, ...],
    *,
    host: bool = False,
) -> ast.Module:
    engine_cls = HostInference if host else DeviceInference
    return engine_cls(module, parse_type, parse_interface, error, enabled_features, host=host).run()


__all__ = [
    "CoreInference",
    "DeviceInference",
    "DeviceInferenceMixin",
    "Error",
    "HostInference",
    "HostInferenceMixin",
    "ParseInterface",
    "ParseType",
    "infer_and_monomorphize_helpers",
]
