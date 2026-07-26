"""Shared pytest setup.

`speech_data_gen` modules create `./logs/*.log` at import time (module-level
`get_logger(...)` calls). Switch the working directory to a throwaway temp dir
before any test module is imported so those logs — and any relative output
paths exercised by tests — never touch the repo. Tests that need the real repo
files resolve them via absolute ``__file__`` paths, so this chdir is safe.
"""

import os
import tempfile

os.chdir(tempfile.mkdtemp(prefix="speech_data_gen_tests_"))
