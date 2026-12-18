import os as _os; _ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), *[".."] * 5)).replace("\\", "/")  # repository root
import sys
from pathlib import Path
FIG = Path(_ROOT) / "outputs" / "V6_Space_Paper" / "figures"
src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
sys.argv = [str(FIG / "make_figure02_architecture.py"), str(out)]
sys.path.insert(0, str(FIG))
g = {"__name__": "__main__", "__file__": str(FIG / "make_figure02_architecture.py")}
exec(compile(src.read_text(encoding="utf-8"), str(FIG / "make_figure02_architecture.py"), "exec"), g)
