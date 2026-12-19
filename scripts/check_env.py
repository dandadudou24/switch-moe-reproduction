"""Environment check for the course project; no training is performed."""
import importlib
import platform
import sys

def main():
    print(f"Python: {platform.python_version()}, OS: {platform.platform()}")
    missing = []
    for module_name in ("torch", "matplotlib", "pytest"):
        try:
            module = importlib.import_module(module_name)
            print(f"{module_name}: {getattr(module, '__version__', 'unknown')}")
            if module_name == "torch":
                print(f"CUDA available: {module.cuda.is_available()}")
        except ImportError as exc:
            missing.append(module_name)
            print(f"{module_name}: unavailable ({exc})")
    if missing:
        print("Install dependencies with: python -m pip install -r requirements.txt")
        return 1
    print("Core dependencies import successfully. Model code and experiments are not checked.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
