from pathlib import Path
from data import DETRData
from model import DETR
from loss import DETRLoss, HungarianMatcher
from torch.utils.data import DataLoader 
from torch import optim, save
from utils.logger import get_logger
from utils.rich_handlers import rich_training_context
from utils.setup import get_classes
import sys 
import torch
from utils.boxes import stacker

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

if __name__ == '__main__': 
    # Initialize logger and handlers
    logger = get_logger("training")
    logger.print_banner()
    CHECKPOINTS_DIR.mkdir(exist_ok=True)
    
    train_dataset = DETRData(str(PROJECT_ROOT / 'data' / 'train')) 
    train_dataloader = DataLoader(train_dataset, batch_size=4, shuffle=True, collate_fn=stacker, drop_last=True) 

    test_dataset = DETRData(str(PROJECT_ROOT / 'data' / 'test'), train=False) 
    test_dataloader = DataLoader(test_dataset, batch_size=4, collate_fn=stacker, drop_last=True) 

    num_classes = len(get_classes())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DETR(num_classes=num_classes).to(device)
    pretrained_path = PROJECT_ROOT / 'pretrained' / '4426_model.pt'
    if pretrained_path.exists():
        model.load_pretrained(str(pretrained_path), allow_class_mismatch=True)
    model.log_model_info()
    model.train() 

    opt = optim.Adam(model.parameters(), lr=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, max(1, len(train_dataloader)*30), T_mult=2)

    weights = {'class_weighting': 1, 'bbox_weighting': 5, 'giou_weighting': 2}
    matcher = HungarianMatcher(weights)
    criterion = DETRLoss(num_classes=num_classes, matcher=matcher, weight_dict=weights, eos_coef=0.1).to(device)

    train_batches = len(train_dataloader)
    test_batches = len(test_dataloader)
    epochs = 100
    
    # Log training configuration
    training_config = {
        "Classes": num_classes,
        "Device": str(device),
        "Total Epochs": epochs,
        "Batch Size": 4,
        "Train Batches": train_batches,
        "Test Batches": test_batches,
        "Learning Rate": 1e-5,
        "Optimizer": "Adam",
        "Scheduler": "CosineAnnealingWarmRestarts"
    }
    logger.print_table("🏋️ Training Configuration", list(training_config.keys()), [list(training_config.values())])
    
    # Start training with rich context
    with rich_training_context() as training_handler:
        for epoch in range(epochs): 
            with training_handler.create_training_progress() as epoch_progress:
                epoch_task = epoch_progress.add_task(f"[bold blue] Progress {epoch+1}/{epochs}", train_loss=0.0, test_loss=0.0, total=train_batches)
                # Training phase
                model.train()
                train_epoch_loss = 0.0 
            
                # Create progress bar for current epoch
                for batch_idx, batch in enumerate(train_dataloader): 
                    X, y = batch
                    X = X.to(device)
                    y = [{'labels': t['labels'].to(device), 'boxes': t['boxes'].to(device)} for t in y]
                    try: 
                        yhat = model(X) 
                        loss_dict = criterion(yhat, y) 
                        weight_dict = criterion.weight_dict
                        
                        # Ensure we sum exactly over the expected weighted keys, and keep tensor dtype
                        losses = loss_dict['labels']['loss_ce']*weight_dict['class_weighting'] + loss_dict['boxes']['loss_bbox']*weight_dict['bbox_weighting'] + loss_dict['boxes']['loss_giou']*weight_dict['giou_weighting']
                        
                        # Calculate loss 
                        train_epoch_loss += losses.item() 
                        
                        # Zero grads
                        opt.zero_grad()
                        
                        # Backward
                        losses.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
                        # Apply
                        opt.step()
                        
                        # Update progress
                        epoch_progress.update(epoch_task, advance=1, train_loss=round(train_epoch_loss/max(1, train_batches),5))
                        
                    except Exception as e: 
                        logger.error(f"Training error at epoch {epoch}, batch {batch_idx}: {str(e)}")
                        logger.error(f"Batch targets: {str(y)}")
                        sys.exit(1)
            
                # Progress lr 
                scheduler.step()
            
                # Test phase
                model.eval()
                test_epoch_loss = 0.0
                with torch.no_grad():
                    for batch_idx, batch in enumerate(test_dataloader):
                        X, y = batch
                        X = X.to(device)
                        y = [{'labels': t['labels'].to(device), 'boxes': t['boxes'].to(device)} for t in y]
                        yhat = model(X)
                        loss_dict = criterion(yhat, y) 
                        weight_dict = criterion.weight_dict
                        losses = loss_dict['labels']['loss_ce']*weight_dict['class_weighting'] + loss_dict['boxes']['loss_bbox']*weight_dict['bbox_weighting'] + loss_dict['boxes']['loss_giou']*weight_dict['giou_weighting']
                        
                        # Calculate loss 
                        test_epoch_loss += losses.item() 
                        epoch_progress.update(epoch_task, advance=0, test_loss=round(test_epoch_loss/max(1, test_batches),5))
                
                # Save checkpoints
                if epoch % 10 == 0 and epoch != 0: 
                    checkpoint_path = CHECKPOINTS_DIR / f"{epoch}_model.pt"
                    save(model.state_dict(), str(checkpoint_path))
                    save(model.state_dict(), str(CHECKPOINTS_DIR / "latest_model.pt"))
                    training_handler.save_checkpoint_status(str(checkpoint_path), epoch)
            
    # Final save
    final_path = CHECKPOINTS_DIR / f"{epoch}_model.pt"
    save(model.state_dict(), str(final_path))
    save(model.state_dict(), str(CHECKPOINTS_DIR / "latest_model.pt"))