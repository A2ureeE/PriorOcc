"""Isolated training entry point. The v175 trainer and its own recipes stay unchanged."""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import random
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import protocol_v191 as protocol


def runner():
    """Bind one private trainer namespace for both fit and checkpoint replay."""
    spec = spec_from_file_location('_student_run_v191_base', Path(__file__).with_name('student_run_v175.py'))
    run = module_from_spec(spec)
    spec.loader.exec_module(run)
    original_identity = run.identity
    original_loader = run.loader

    def recipe(tag):
        protocol.require(tag in protocol.ARMS, 'Expected one of '+str(protocol.ARMS))
        return protocol

    def identity(args, trainset, val, paths):
        protocol.require(args.init == 'mini' and args.batch == 4, 'Use calibrated mini statistics and B4')
        signature = original_identity(args, trainset, val, paths)
        signature['code'][Path(__file__).name] = run.digest(Path(__file__))
        seed, size, arm, length = args.seed, args.batch, args.mode, len(trainset)
        plans = []

        def order(n, s, epoch, b):
            protocol.require((n, s, b) == (length, seed, size) and 0 <= epoch <= len(plans),
                             'Different training schedule')
            # v175 verifies a completed run by replaying the empty next prefix.
            return [] if epoch == len(plans) else [list(batch) for batch in plans[epoch]]

        h = sha256()
        for epoch in range(args.epochs):
            group = protocol.batches(trainset, arm, seed, epoch, size)
            plans.append(tuple(map(tuple, group)))
            h.update(run.encode(group))
        signature.update(version='v191', batch_order_sha256=h.hexdigest(), spatial_bn='fixed',
                         grouped_io=True, sync=arm.endswith(('_sync', '_reuse')),
                         reuse=arm.endswith('_reuse'))
        run.batches = order
        return signature

    def loader(ds, order, workers, seed):
        source = protocol.GroupedWindows(ds) if ds.split == 'train' else ds
        return original_loader(source, order, workers, seed)

    def configure(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.set_num_threads(1)
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False

    run.recipe, run.identity, run.loader, run.configure = recipe, identity, loader, configure
    return run


if __name__ == '__main__':
    trainer = runner()
    parser = trainer.parser()
    parser.set_defaults(mode='pairs_reuse')
    trainer.main(parser.parse_args())
