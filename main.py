"""Training and held-out evaluation for random and entity cold-start splits."""
import argparse
import json
import os
from pathlib import Path

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['davis', 'kiba'], default='davis')
    p.add_argument('--split_mode', choices=['standard', 'new_drug', 'new_target', 'all_new'], default='standard')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--gpu', default='0', help='CUDA device ID, or cpu')
    p.add_argument('--batch_size', type=int, default=None)
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--num_workers', type=int, default=0)
    p.add_argument('--resume', default=None)
    p.add_argument('--checkpoint', default=None, help='Evaluate a saved best_model.pth without training')
    p.add_argument('--cv_folds', type=int, default=0, help='Entity cold-start CV; 0 disables')
    p.add_argument('--check-data', action='store_true')
    return p.parse_args()

def check_data(dataset):
    root = Path('data') / dataset
    missing = [str(root / x) for x in ['ligands_can.txt', 'proteins.txt', 'Y', 'aln', 'pconsc4', 'pocket'] if not (root / x).exists()]
    if missing:
        raise FileNotFoundError('Missing required data:\n' + '\n'.join(missing))
    proteins = json.loads((root / 'proteins.txt').read_text())
    valid = [k for k in proteins if all(((root / folder / (k + ext)).is_file() for folder, ext in [('aln', '.aln'), ('pconsc4', '.npy'), ('pocket', '.json')]))]
    print(f'{dataset}: {len(valid)}/{len(proteins)}targets have all structural inputs.')
    if not valid:
        raise ValueError('No usable protein targets. See README data preparation instructions.')
    return valid

def main():
    args = parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = '' if args.gpu == 'cpu' else args.gpu
    check_data(args.dataset)
    if args.check_data:
        return
    if args.cv_folds and (args.cv_folds < 3 or args.split_mode == 'standard'):
        raise ValueError('--cv_folds requires at least 3 folds and an entity cold-start split.')
    if args.cv_folds and (args.resume or args.checkpoint):
        raise ValueError('Resume/evaluate one experiment at a time, without --cv_folds.')
    import torch
    from torch_geometric.loader import DataLoader
    from config import config
    from data_process import SPEACERDataset, ProteinTokenizer, load_raw_data, generate_cold_start_csvs, generate_cold_start_folds
    from model import create_speacer_model
    from training import train_speacer_model, test_model
    from utils import setup_seed, get_available_device
    config.data.DATASET = args.dataset
    config.data.PROCESSED_DATA_DIR = f'data/processed/{args.dataset}/{args.split_mode}/seed{args.seed}'
    config.device.SEED = args.seed
    config.device.NUM_WORKERS = args.num_workers
    if args.batch_size is not None:
        config.training.BATCH_SIZE = args.batch_size
    if args.epochs is not None:
        config.training.NUM_EPOCHS = args.epochs
    if config.training.NUM_EPOCHS < 1 or config.training.BATCH_SIZE < 1:
        raise ValueError('Epochs and batch size must be positive.')
    setup_seed(args.seed)
    device = get_available_device()
    config.device.DEVICE = device
    base = f'data/rigorous_split/{args.dataset}_{args.split_mode}'
    if args.cv_folds:
        generate_cold_start_folds(args.dataset, args.split_mode, seed=args.seed, n_folds=args.cv_folds)
    else:
        paths = [Path(f'{base}_{s}_seed{args.seed}.csv') for s in ['train', 'valid', 'test']]
        if not all((p.exists() for p in paths)):
            generate_cold_start_csvs(args.dataset, seed=args.seed)
    drug_graphs, protein_graphs = load_raw_data([args.dataset])
    tokenizer = ProteinTokenizer()
    results = []
    for fold in range(args.cv_folds or 1):
        setup_seed(args.seed)
        prefix = f'{base}_fold{fold}' if args.cv_folds else base
        datasets = {s: SPEACERDataset(f'{prefix}_{s}_seed{args.seed}.csv', drug_graphs, protein_graphs, tokenizer) for s in ['train', 'valid', 'test']}
        for s, dataset in datasets.items():
            if len(dataset) == 0:
                raise ValueError(f'Empty {s}split')
            failed = set(dataset.target_keys) - {k for k, v in protein_graphs.items() if v is not None}
            if failed:
                raise ValueError(f'Protein graph construction failed for {sorted(failed)}')
        entities = {'standard': [], 'new_drug': ['compound_iso_smiles'], 'new_target': ['target_key'], 'all_new': ['compound_iso_smiles', 'target_key']}[args.split_mode]
        for entity in entities:
            for left, right in [('train', 'valid'), ('train', 'test'), ('valid', 'test')]:
                if set(datasets[left].df[entity]) & set(datasets[right].df[entity]):
                    raise ValueError(f'Entity leakage: {entity}overlaps between {left}and {right}')
        loaders = {s: DataLoader(d, batch_size=config.training.BATCH_SIZE, shuffle=s == 'train', num_workers=args.num_workers, follow_batch=['protein_x']) for s, d in datasets.items()}
        model = create_speacer_model().to(device)
        if args.checkpoint:
            model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
            metrics = test_model(model, loaders['test'], device)
        else:
            name = f'SPEACER_{args.dataset}_{args.split_mode}_seed{args.seed}'
            if args.cv_folds:
                name += f'_fold{fold}'
            if args.resume:
                name = Path(args.resume).resolve().parent.name
            model, logger, best_loss = train_speacer_model(model, loaders['train'], loaders['valid'], experiment_name=name, resume_path=args.resume)
            model.load_state_dict(torch.load(Path(logger.log_dir) / 'best_model.pth', map_location=device, weights_only=True))
            metrics = test_model(model, loaders['test'], device, logger)
            Path(logger.log_dir, 'final_summary.json').write_text(json.dumps({'seed': args.seed, 'split_mode': args.split_mode, 'fold': fold if args.cv_folds else None, 'best_val_loss': best_loss, 'test_metrics': metrics, 'config': config.to_dict()}, indent=2))
        results.append(metrics)
    if args.cv_folds:
        import numpy as np
        summary = {k: {'mean': float(np.mean([r[k] for r in results])), 'std': float(np.std([r[k] for r in results]))} for k in results[0]}
        dest = Path(config.logging.OUTPUT_ROOT) / f'cv_{args.dataset}_{args.split_mode}_seed{args.seed}.json'
        dest.write_text(json.dumps({'folds': results, 'summary': summary}, indent=2))
        print(dest)
if __name__ == '__main__':
    main()
