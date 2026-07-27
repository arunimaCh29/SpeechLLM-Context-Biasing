"""Shared pytest setup."""

import os
import tempfile

os.chdir(tempfile.mkdtemp(prefix="speech_data_gen_tests_"))
