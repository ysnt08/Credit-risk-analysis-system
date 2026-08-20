from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_ROOT = PROJECT_ROOT / "credit-risk-analysis"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))


def run_training() -> None:
    script = APP_ROOT / "src" / "train_model.py"
    if not script.exists():
        raise FileNotFoundError(f"Training script not found: {script}")

    subprocess.run([sys.executable, str(script)], check=True, cwd=str(APP_ROOT))


def main() -> None:
    print("Credit Risk Analysis workspace")
    print(f"Project folder: {APP_ROOT}")
    print("Available actions:")
    print("  1. python main.py train")
    print("  2. python main.py run-app")
    print("  3. python main.py predict")

    if len(sys.argv) > 1:
        action = sys.argv[1].lower()
        if action == "train":
            run_training()
            return
        if action == "run-app":
            subprocess.run([
                sys.executable,
                "-m",
                "streamlit",
                "run",
                "app.py",
                "--server.headless",
                "true",
            ], check=True, cwd=str(APP_ROOT))
            return
        if action == "predict":
            sample = {
                "person_age": 35,
                "person_income": 65000.0,
                "person_home_ownership": "RENT",
                "person_emp_length": 5.0,
                "loan_intent": "PERSONAL",
                "loan_grade": "B",
                "loan_amnt": 15000.0,
                "loan_int_rate": 12.5,
                "loan_percent_income": 0.23,
                "cb_person_default_on_file": "N",
                "cb_person_cred_hist_length": 6.0,
            }
            from src.predict import predict_and_explain

            print(predict_and_explain(sample))
            return

        print(f"Unknown action: {action}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
