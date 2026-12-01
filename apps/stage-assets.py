"""Stage the runtime files beside the build-tree executable."""

from pathlib import Path
import shutil
import sys

stamp = Path(sys.argv[1])
destinations = sys.argv[2::2]
sources = sys.argv[3::2]
for destination, source in zip(destinations, sources, strict=True):
    directory = stamp.parent / destination
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, directory / Path(source).name)
stamp.touch()
