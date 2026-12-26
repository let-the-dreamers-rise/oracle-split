"""Load the maintainers' fixes over the released packages, without changing the installation.

    python fixes.py            build overlay/ from the installed files and patches/*.patch
    pytest -p fixes            run tests on the packages as released
    FIX=1 pytest -p fixes      run the same tests with the fixes loaded in place of the released modules
    FIX=2 pytest -p fixes      the fixes, plus two formulas changed to what their documentation says (see README, "Two open disagreements")
"""
import importlib.abc, importlib.util, os, re, shutil, subprocess, sys, sysconfig
HERE = os.path.dirname(os.path.abspath(__file__))
OVERLAY = os.path.join(HERE, "overlay")
DOCS = [("scoringrules/_interval.py", "alpha / 2", "2 / alpha"),
        ("xclim/compute/_threshold.py", "tasmax <= thresh,\n        thresh - tas,\n        xr.where(\n            tas <= thresh,",
         "tasmax < thresh,\n        thresh - tas,\n        xr.where(\n            tas < thresh,")]

def build():
    site = sysconfig.get_paths()["purelib"]
    shutil.rmtree(OVERLAY, ignore_errors=True)
    for p in sorted(os.listdir(os.path.join(HERE, "patches"))):
        diff = os.path.join(HERE, "patches", p)
        for f in re.findall(r"^\+\+\+ b/(\S+)", open(diff).read(), re.M):
            to = os.path.join(OVERLAY, f)
            if not os.path.exists(to):
                os.makedirs(os.path.dirname(to), exist_ok=True)
                shutil.copy(os.path.join(site, f), to)
        subprocess.run(["patch", "-s", "-p1", "--no-backup-if-mismatch", "-d", OVERLAY, "-i", diff], check=True)
    shutil.rmtree(OVERLAY + "2", ignore_errors=True); shutil.copytree(OVERLAY, OVERLAY + "2")
    for f, old, new in DOCS:
        to = os.path.join(OVERLAY + "2", f)
        if not os.path.exists(to): shutil.copy(os.path.join(site, f), to)
        s = open(to).read(); assert s.count(old) == 1, (f, s.count(old)); open(to, "w").write(s.replace(old, new))

class Finder(importlib.abc.MetaPathFinder):
    used = []
    def find_spec(self, name, path=None, target=None):
        f = os.path.join(OVERLAY + os.environ["FIX"].replace("1", ""), *name.split(".")) + ".py"
        if os.path.exists(f):
            self.used.append(name)
            return importlib.util.spec_from_file_location(name, f)

if __name__ == "__main__": build()
elif os.environ.get("FIX") in ("1", "2"):
    assert os.path.isdir(OVERLAY), "run fixes.py first"
    sys.meta_path.insert(0, Finder())
