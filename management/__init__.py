"""目标生命周期、身份承载与遮挡管理。"""

from .lifecycle import (
    LifecyclePolicy,
    LifecycleState,
    TrackLifecycle,
    purge_deleted,
)
from .occlusion import (
    OcclusionConfig,
    OcclusionManager,
    occlusion_fraction,
)
from .target import TargetManager, TargetRecord

__all__ = [
    "LifecyclePolicy",
    "LifecycleState",
    "OcclusionConfig",
    "OcclusionManager",
    "TargetManager",
    "TargetRecord",
    "TrackLifecycle",
    "occlusion_fraction",
    "purge_deleted",
]
