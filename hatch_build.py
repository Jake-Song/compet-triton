"""Build the MiniNPU extension for the interpreter that will load it."""

import subprocess
import sys
import sysconfig

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        subprocess.run(["make", "-C", "mininpu", f"PYTHON={sys.executable}"], check=True)
        build_data.update(infer_tag=True, pure_python=False)
        build_data["artifacts"].append("mininpu/_native" + sysconfig.get_config_var("EXT_SUFFIX"))
