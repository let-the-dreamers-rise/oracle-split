"""Run the docs-only spotpy tests and check that exactly the three triaged functions are flagged."""
import os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-W", "ignore", "-rf", "--tb=no",
                      os.path.join(HERE, "test_sb.py")], capture_output=True, text=True).stdout
failed = sorted({m.group(1).split("__")[0] for m in re.finditer(r"^FAILED \S+::test_(\w+)", out, re.M)})
print(out.strip().splitlines()[-1]); print("flagged functions:", failed)
assert failed == ["lognashsutcliffe", "pbias", "volume_error"], failed
