"""Phase 1 engine plan builders."""

from eurokitty.engines.basalt import build_basalt_plan
from eurokitty.engines.crucible import build_crucible_plan
from eurokitty.engines.faf import build_faf_plan
from eurokitty.engines.gufo import build_gufo_plan
from eurokitty.engines.hyperflare import build_hyperflare_plan
from eurokitty.engines.llamacpp import build_llamacpp_plan
from eurokitty.engines.radiance import build_radiance_plan
from eurokitty.engines.strata import build_strata_plan
from eurokitty.engines.tensorfold import build_tensorfold_plan

ENGINE_BUILDERS = {
    "faf": build_faf_plan,
    "crucible": build_crucible_plan,
    "gufo": build_gufo_plan,
    "radiance": build_radiance_plan,
    "basalt": build_basalt_plan,
    "hyperflare": build_hyperflare_plan,
    "strata": build_strata_plan,
    "tensorfold": build_tensorfold_plan,
    "llamacpp": build_llamacpp_plan,
}

__all__ = [
    "ENGINE_BUILDERS",
    "build_basalt_plan",
    "build_crucible_plan",
    "build_faf_plan",
    "build_gufo_plan",
    "build_hyperflare_plan",
    "build_llamacpp_plan",
    "build_radiance_plan",
    "build_strata_plan",
    "build_tensorfold_plan",
]
