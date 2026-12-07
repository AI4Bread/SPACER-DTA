import os
import torch
import torch.nn as nn
from tqdm import tqdm
import time
import pandas as pd
from datetime import datetime
from config import config
from utils import plot_prediction_vs_actual, to_device, get_available_device, setup_experiment, calculate_comprehensive_metrics

def train_epoch(model, train_loader, optimizer, device):
    model.train()
    total_losses = {'total': 0.0, 'mse': 0.0, 'protein_cl': 0.0, 's3gcl': 0.0}
    num_batches = len(train_loader)
    accumulation_steps = max(1, config.training.GRAD_ACCUMULATION_STEPS)
    pbar = tqdm(train_loader, desc='Training', leave=False)
    optimizer.zero_grad()
    for batch_idx, batch in enumerate(pbar):
        batch = to_device(batch, device)
        outputs = model(batch)
        if isinstance(model, torch.nn.DataParallel):
            losses = model.module.compute_losses(outputs, batch.y)
        else:
            losses = model.compute_losses(outputs, batch.y)
        group_size = min(accumulation_steps, num_batches - batch_idx // accumulation_steps * accumulation_steps)
        loss = losses['total'] / group_size
        loss.backward()
        if (batch_idx + 1) % accumulation_steps == 0 or batch_idx + 1 == num_batches:
            if config.training.USE_GRAD_CLIP:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.GRAD_CLIP_VALUE)
            optimizer.step()
            optimizer.zero_grad()
        for key in total_losses:
            if key in losses:
                total_losses[key] += losses[key].item()
        current_lr = optimizer.param_groups[0]['lr']
        pbar.set_postfix({'Loss': f"{losses['total'].item():.4f}", 'LR': f'{current_lr:.2e}'})
    avg_losses = {key: value / num_batches for key, value in total_losses.items()}
    return (avg_losses, optimizer.param_groups[0]['lr'])

def validate_model(model, val_loader, device):
    model.eval()
    all_preds = []
    all_targets = []
    total_loss = 0.0
    with torch.no_grad():
        for batch in tqdm(val_loader, desc='Validation', leave=False):
            batch = to_device(batch, device)
            outputs = model(batch)
            if isinstance(model, torch.nn.DataParallel):
                predictions = outputs['predictions']
            else:
                predictions = outputs['predictions']
            loss = nn.MSELoss()(predictions, batch.y)
            total_loss += loss.item()
            all_preds.extend(predictions.cpu().numpy())
            all_targets.extend(batch.y.cpu().numpy())
    metrics = calculate_comprehensive_metrics(all_targets, all_preds)
    avg_loss = total_loss / len(val_loader)
    return (metrics, avg_loss)

def test_model(model, test_loader, device, logger=None):
    print('\n' + '=' * 60)
    print('MODEL TESTING')
    print('=' * 60)
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for batch in tqdm(test_loader, desc='Testing'):
            batch = to_device(batch, device)
            outputs = model(batch)
            if isinstance(model, torch.nn.DataParallel):
                predictions = outputs['predictions']
            else:
                predictions = outputs['predictions']
            all_preds.extend(predictions.cpu().numpy())
            all_targets.extend(batch.y.cpu().numpy())
    metrics = calculate_comprehensive_metrics(all_targets, all_preds)
    print(f'\nTest Results:')
    for k, v in metrics.items():
        print(f'  {k.upper()}: {v:.4f}')
    if logger:
        logger.log_test_results(metrics, all_preds, all_targets)
        plot_path = os.path.join(logger.log_dir, 'test_predictions.png')
        plot_prediction_vs_actual(all_targets, all_preds, plot_path)
    return metrics
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingWarmRestarts

def train_speacer_model(model, train_loader, val_loader, experiment_name=None, resume_path=None):
    device = get_available_device()
    if experiment_name is None:
        experiment_name = f"SPEACER_{config.data.DATASET}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    logger, exp_dir = setup_experiment(experiment_name)
    csv_log_path = os.path.join(exp_dir, 'training_log.csv')
    optimizer = torch.optim.Adam(model.parameters(), lr=config.training.LEARNING_RATE, weight_decay=config.training.WEIGHT_DECAY)
    scheduler = None
    if config.training.USE_SCHEDULER:
        if config.training.SCHEDULER_TYPE == 'plateau':
            print('Using ReduceLROnPlateau Scheduler')
            scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=config.training.SCHEDULER_FACTOR, patience=config.training.SCHEDULER_PATIENCE, min_lr=config.training.SCHEDULER_MIN_LR)
        elif config.training.SCHEDULER_TYPE == 'cosine':
            print('Using CosineAnnealingWarmRestarts Scheduler')
            scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=config.training.SCHEDULER_T0, T_mult=config.training.SCHEDULER_TMULT, eta_min=config.training.SCHEDULER_MIN_LR)
    best_metric_value = float('inf')
    start_epoch = 0
    if resume_path and os.path.exists(resume_path):
        print(f'Resuming training from: {resume_path}')
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        if isinstance(model, torch.nn.DataParallel):
            model.module.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if checkpoint['scheduler_state_dict']:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_metric_value = checkpoint.get('best_metric_value', float('inf'))
        print(f'Successfully resumed from Epoch {start_epoch}')
    df_header = pd.DataFrame(columns=['epoch', 'lr', 'time', 'train_loss', 'val_loss', 'val_mse', 'val_ci'])
    if not os.path.exists(csv_log_path):
        df_header.to_csv(csv_log_path, index=False)
    print(f'Training started. Logs will be saved to: {csv_log_path}')
    cycle_len = config.training.SCHEDULER_T0
    cycle_idx = 0
    next_restart_epoch = cycle_len - 1
    if config.training.SCHEDULER_TYPE not in ['cosine']:
        next_restart_epoch = -1
    if start_epoch > 0 and next_restart_epoch != -1:
        while next_restart_epoch < start_epoch:
            cycle_len = cycle_len * config.training.SCHEDULER_TMULT
            next_restart_epoch += cycle_len
            cycle_idx += 1
        print(f'Snapshot logic synced: Next snapshot at Epoch {next_restart_epoch}(Cycle {cycle_idx})')
    for epoch in range(start_epoch, config.training.NUM_EPOCHS):
        start_time = time.time()
        train_losses, current_lr = train_epoch(model, train_loader, optimizer, device)
        val_metrics, val_loss = validate_model(model, val_loader, device)
        if scheduler is not None:
            if config.training.SCHEDULER_TYPE == 'plateau':
                scheduler.step(val_loss)
            else:
                scheduler.step()
                current_lr = optimizer.param_groups[0]['lr']
        epoch_time = time.time() - start_time
        log_data = {'epoch': epoch, 'lr': current_lr, 'time': epoch_time, 'train_loss': train_losses['total'], 'val_loss': val_loss, 'val_mse': val_metrics['mse'], 'val_ci': val_metrics['ci']}
        pd.DataFrame([log_data]).to_csv(csv_log_path, mode='a', header=False, index=False)
        print(f"Epoch {epoch:03d} | LR: {current_lr:.2e} | Train loss: {train_losses['total']:.4f} | Val MSE: {val_metrics['mse']:.4f} | Val CI: {val_metrics['ci']:.4f}")
        if val_loss < best_metric_value:
            best_metric_value = val_loss
            state_dict = model.module.state_dict() if isinstance(model, torch.nn.DataParallel) else model.state_dict()
            torch.save(state_dict, os.path.join(exp_dir, 'best_model.pth'))
            print(f'New best model saved! (Val Loss: {val_loss:.4f})')
        if config.training.SCHEDULER_TYPE == 'cosine':
            if epoch == next_restart_epoch:
                print(f'Snapshot saved at end of Cycle {cycle_idx}! (Epoch {epoch})')
                cycle_save_path = os.path.join(exp_dir, f'snapshot_cycle_{cycle_idx}_epoch_{epoch}.pth')
                state_dict = model.module.state_dict() if isinstance(model, torch.nn.DataParallel) else model.state_dict()
                torch.save(state_dict, cycle_save_path)
                cycle_len = cycle_len * config.training.SCHEDULER_TMULT
                next_restart_epoch += cycle_len
                cycle_idx += 1
        checkpoint = {'epoch': epoch, 'model_state_dict': model.module.state_dict() if isinstance(model, torch.nn.DataParallel) else model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None, 'best_metric_value': best_metric_value}
        torch.save(checkpoint, os.path.join(exp_dir, 'latest_checkpoint.pth'))
        print(f'Checkpoint saved at epoch {epoch}')
    return (model, logger, best_metric_value)
