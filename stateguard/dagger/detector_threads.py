"""CPU settings for the frozen detector and its worker processes."""
import os


THREAD_ENV = ('SG_DETECTOR_TORCH_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
              'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'TOKENIZERS_PARALLELISM')


def configure_detector_environment(env):
    """Set the tokenizer fork policy before imports; leave numerical runtimes alone."""
    env['TOKENIZERS_PARALLELISM'] = 'false'


def configure_detector_torch(torch):
    """Use native PyTorch threading unless the caller supplies a thread count."""
    requested = os.environ.get('SG_DETECTOR_TORCH_THREADS')
    if requested is None:
        omp = os.environ.get('OMP_NUM_THREADS')
        if omp is None:
            return
        # OpenMP can specify a list for nested regions. PyTorch uses the outer level.
        requested = omp.split(',', 1)[0]
    try:
        count = int(requested)
        if count < 1:
            raise ValueError
    except ValueError as exc:
        raise ValueError('The requested detector thread count must be a positive integer') from exc
    if torch.get_num_threads() != count:
        torch.set_num_threads(count)
