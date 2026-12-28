"""Install the native command where it has passed the command comparisons."""

import platform
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import warnings

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel
from distutils.command.build_scripts import build_scripts


class Scripts(build_scripts):
    native = False

    def run(self):
        super().run()
        if self.dry_run:
            return
        directory = Path(self.build_dir).resolve()
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            binary = Path(tmp, "scuba-decide")
            try:
                subprocess.run(
                    ["blood", "build", "decide.main", "-o", binary],
                    cwd="native",
                    check=True,
                )
                subprocess.run([binary, "--version"], check=True)
            except (OSError, subprocess.CalledProcessError) as error:
                warnings.warn(f"Using the Python command: {error}")
                return
            binary.replace(directory / binary.name)
            self.native = True


class Wheel(bdist_wheel):
    def get_tag(self):
        scripts = self.get_finalized_command("build_scripts")
        if isinstance(scripts, Scripts) and scripts.native:
            major = platform.mac_ver()[0].split(".")[0]
            return "py3", "none", f"macosx_{major}_0_arm64"
        return super().get_tag()


if sys.platform == "darwin" and platform.machine() == "arm64" and shutil.which("blood"):
    setup(
        scripts=["bin/scuba-decide"],
        cmdclass={"build_scripts": Scripts, "bdist_wheel": Wheel},
    )
else:
    setup(entry_points={"console_scripts": ["scuba-decide = scuba_decide:main"]})
