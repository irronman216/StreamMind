"""Check local Python, PyTorch, CUDA, and Triton environment."""

import platform
import sys


def main() -> None:
    print(f"Python: {sys.version.split()[0]} ({platform.system()} {platform.machine()})")

    try:
        import torch

        print(f"PyTorch: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA version: {torch.version.cuda}")
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                mem_gb = props.total_memory / (1024**3)
                print(
                    f"GPU {idx}: {props.name} "
                    f"(sm_{props.major}{props.minor}, {mem_gb:.1f} GiB)"
                )
    except ImportError:
        print("PyTorch: not installed")

    try:
        import triton

        print(f"Triton: {triton.__version__}")
    except ImportError:
        print("Triton: not installed")


if __name__ == "__main__":
    main()
