#!/usr/bin/env python
import subprocess
import sys

result = subprocess.run([sys.executable, "-m", "pytest", "tests/", "-v"], capture_output=True, text=True, timeout=300)
print(result.stdout)
print(result.stderr, file=sys.stderr)
sys.exit(result.returncode)