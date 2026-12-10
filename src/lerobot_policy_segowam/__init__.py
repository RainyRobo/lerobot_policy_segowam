"""SeGo-WAM policy plugin, discovered by LeRobot's package prefix."""

from .configuration_segowam import SeGoWAMConfig
from .modeling_segowam import SeGoWAMPolicy
from .processor_segowam import make_segowam_pre_post_processors

__all__ = ["SeGoWAMConfig", "SeGoWAMPolicy", "make_segowam_pre_post_processors"]
