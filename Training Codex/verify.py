"""Keep the harness's replay output inside the submission directory."""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
from benchmark import eval_harness

if __name__ == "__main__":
    # After imports, the only use of this path in main() is the replay destination.
    eval_harness._SIM_DIR = Path(__file__).resolve().parent
    eval_harness.main()
