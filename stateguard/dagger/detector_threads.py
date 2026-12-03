"""Process-local CPU settings for the official paired OSWorld evaluation."""
import os


PROFILE_KEY = "SG_DETECTOR_CPU_PROFILE"
PROFILE = "official-osworld-4x2"
THREAD_ENV = {
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "4",
    "NUMEXPR_NUM_THREADS": "4",
    "TOKENIZERS_PARALLELISM": "false",
}


def enable_official_cpu_profile():
    """Call before importing numerical libraries in each queue worker."""
    os.environ.update(THREAD_ENV)
    os.environ[PROFILE_KEY] = PROFILE


def configure_detector_torch(torch):
    """Configure an opted-in detector process before model construction."""
    if os.environ.get(PROFILE_KEY) != PROFILE:
        return
    if torch.get_num_interop_threads() != 2:
        torch.set_num_interop_threads(2)
    if torch.get_num_threads() != 4:
        torch.set_num_threads(4)
