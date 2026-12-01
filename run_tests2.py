import sys
import pytest

# Run pytest programmatically
exit_code = pytest.main(["tests/", "-v", "--tb=short"])
print(f"Exit code: {exit_code}")
sys.exit(exit_code)