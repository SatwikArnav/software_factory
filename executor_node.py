import tempfile
import subprocess
import os
from typing import Dict, Any
from state import AppState


def executor_node(state: AppState) -> Dict[str, Any]:
    print(f"\n[Sandbox] Spinning up execution environment for {state.current_feature.name}")

    if not state.current_feature or not state.test_suite or not state.app_code:
        raise ValueError("Executor Node missing required state components.")

    with tempfile.TemporaryDirectory() as temp_dir:
        for filename, code_content in state.app_code.items():
            with open(os.path.join(temp_dir, filename), "w", encoding="utf-8") as f:
                f.write(code_content)

        with open(os.path.join(temp_dir, "test_current_feature.py"), "w", encoding="utf-8") as f:
            f.write(state.test_suite)

        with open(os.path.join(temp_dir, "__init__.py"), "w") as f:
            pass

        try:
            import venv
            import sys

            print(f"[Sandbox] Creating virtual environment and installing dependencies...")
            venv_dir = os.path.join(temp_dir, "venv")
            venv.create(venv_dir, with_pip=True)

            if os.name == 'nt':
                pip_exe = os.path.join(venv_dir, "Scripts", "pip.exe")
                python_exe = os.path.join(venv_dir, "Scripts", "python.exe")
            else:
                pip_exe = os.path.join(venv_dir, "bin", "pip")
                python_exe = os.path.join(venv_dir, "bin", "python")

            packages_to_install = ["pytest", "pytest-mock"]
            if getattr(state, "tech_spec", None) and getattr(state.tech_spec, "required_packages", None):
                packages_to_install.extend(state.tech_spec.required_packages)

            subprocess.run(
                [pip_exe, "install"] + packages_to_install,
                cwd=temp_dir,
                capture_output=True,
                text=True,
                check=False
            )

            env = os.environ.copy()
            env["PYTHONPATH"] = temp_dir

            result = subprocess.run(
                [python_exe, "-m", "pytest", "test_current_feature.py"],
                cwd=temp_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=30
            )

            if result.returncode == 0:
                print("[Sandbox] SUCCESS: All tests passed!")
                return {
                    "test_results": "SUCCESS",
                    "tdd_loop_count": 0,
                    "completed_features": [state.current_feature.name]
                }
            else:
                print(f"[Sandbox] FAILED: Tests failed. (Attempt {state.tdd_loop_count + 1})")
                full_log = result.stdout + "\n" + result.stderr
                truncated_log = full_log[-4000:] if len(full_log) > 4000 else full_log
                return {
                    "test_results": truncated_log,
                    "tdd_loop_count": state.tdd_loop_count + 1
                }

        except subprocess.TimeoutExpired:
            print(f"[Sandbox] TIMEOUT: Code took too long to execute. (Attempt {state.tdd_loop_count + 1})")
            return {
                "test_results": "CRITICAL ERROR: subprocess execution timed out after 30 seconds. You likely wrote an infinite loop.",
                "tdd_loop_count": state.tdd_loop_count + 1
            }
        except Exception as e:
            print(f"[Sandbox] SYSTEM ERROR: {str(e)}")
            return {
                "test_results": f"SYSTEM ERROR executing pytest: {str(e)}",
                "tdd_loop_count": state.tdd_loop_count + 1
            }
