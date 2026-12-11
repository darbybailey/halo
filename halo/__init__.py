"""Process-wide defaults that must be set before torch and transformers import."""

import os

from halo.env import env_positive_int
from halo.log import configure_root_logging

# Tokenizer parallelism deadlocks against dataset multiprocessing; setdefault so a user export wins.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
configure_root_logging()

import torch  # noqa: E402  after the logging setup above

# One CPU thread per rank: ranks share a host and compute runs on the GPU, so extra threads contend.
torch.set_num_threads(env_positive_int("HALO_TORCH_NUM_THREADS", 1))

import transformers  # noqa: E402

transformers.logging.set_verbosity_info()
transformers.logging.enable_default_handler()
transformers.logging.enable_explicit_format()

# Must precede any transformers modeling import, which binds the hub-kernel fallback factory at import time.
import importlib.util  # noqa: E402
import sys  # noqa: E402


class _HaloHubKernelLoader:
    def __init__(self, inner):
        self._inner = inner

    def create_module(self, spec):
        return self._inner.create_module(spec) if hasattr(self._inner, "create_module") else None

    def exec_module(self, module):
        self._inner.exec_module(module)
        import halo.kernels.hub_kernel_dispatch  # noqa: F401


class _HaloHubKernelHook:
    def find_spec(self, fullname, path, target=None):
        if fullname != "transformers.integrations.hub_kernels":
            return None
        if self in sys.meta_path:
            sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        if spec is not None and spec.loader is not None:
            spec.loader = _HaloHubKernelLoader(spec.loader)
        return spec


if "transformers.integrations.hub_kernels" in sys.modules:
    import halo.kernels.hub_kernel_dispatch  # noqa: E402, F401
else:
    sys.meta_path.insert(0, _HaloHubKernelHook())
