import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import PathogenDataset
from model import UNetGenerator, PatchGANDiscriminator
import time
import os
import csv
import torch.nn.functional as F

def scaled_gradient_loss(pred, target):
                                                          
    def get_grads(x):
        gx = x[:, :, :, :-1] - x[:, :, :, 1:]
        gy = x[:, :, :-1, :] - x[:, :, 1:, :]
        return gx, gy
        
    pgx, pgy = get_grads(pred)
    tgx, tgy = get_grads(target)
    
    return F.l1_loss(pgx, tgx) + F.l1_loss(pgy, tgy)

def train_v2_physics():
              
    DATA_DIR = "dataset/"                                
    CHECKPOINT_DIR = "checkpoints/"                                      
    LOG_FILE = "train_log_v2_physics.csv"
    
                                      
    BATCH_SIZE = 4
    EPOCHS = 50                                       
    LR = 0.0002                                    
    
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")
    
             
    dataset = PathogenDataset(DATA_DIR)
    print(f"Dataset Size: {len(dataset)} samples")
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    
                          
    generator = UNetGenerator(in_channels=6, out_channels=6).to(device)
    discriminator = PatchGANDiscriminator(in_channels=6 + 6).to(device)
    
                                                          
    def weights_init(m):
        if isinstance(m, nn.Conv2d):
            nn.init.normal_(m.weight.data, 0.0, 0.02)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.normal_(m.weight.data, 1.0, 0.02)
            nn.init.constant_(m.bias.data, 0)
            
    generator.apply(weights_init)
    discriminator.apply(weights_init)

          
    criterion_GAN = nn.MSELoss() 
    criterion_L1 = nn.L1Loss()
    
             
    lambda_pixel = 100
    lambda_grad = 20                     
    
                
    optimizer_G = optim.Adam(generator.parameters(), lr=LR, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(discriminator.parameters(), lr=LR, betas=(0.5, 0.999))
    
    with open(LOG_FILE, 'w') as f:
        writer = csv.writer(f)
        writer.writerow(['Epoch', 'Batch', 'G_Loss', 'D_Loss', 'L1_Loss', 'Grad_Loss'])

    print("Starting V2 Physics Full Training...")
    start_time = time.time()
    
    for epoch in range(EPOCHS):
        epoch_start = time.time()
        for i, (inputs, targets) in enumerate(dataloader):
            inputs = inputs.to(device)
            targets = targets.to(device)
            
                             
            optimizer_G.zero_grad()
            
            fake_targets = generator(inputs)
            pred_fake = discriminator(inputs, fake_targets)
            valid = torch.ones_like(pred_fake, requires_grad=False)
            
            loss_GAN = criterion_GAN(pred_fake, valid)
            loss_pixel = criterion_L1(fake_targets, targets)
            loss_grad = scaled_gradient_loss(fake_targets, targets)
            
                      
            loss_G = loss_GAN + lambda_pixel * loss_pixel + lambda_grad * loss_grad
            loss_G.backward()
            optimizer_G.step()
            
                             
            optimizer_D.zero_grad()
            pred_real = discriminator(inputs, targets)
            loss_real = criterion_GAN(pred_real, valid)
            pred_fake = discriminator(inputs, fake_targets.detach())
            fake = torch.zeros_like(pred_fake, requires_grad=False)
            loss_fake = criterion_GAN(pred_fake, fake)
            loss_D = 0.5 * (loss_real + loss_fake)
            loss_D.backward()
            optimizer_D.step()
            
            if i % 50 == 0:
                print(f"[Epoch {epoch}/{EPOCHS}] [Batch {i}/{len(dataloader)}] "
                      f"G:{loss_G.item():.4f} D:{loss_D.item():.4f} Grad:{loss_grad.item():.4f}")
                with open(LOG_FILE, 'a') as f:
                    writer = csv.writer(f)
                    writer.writerow([epoch, i, loss_G.item(), loss_D.item(), loss_pixel.item(), loss_grad.item()])
        
        print(f"Epoch {epoch} done in {time.time() - epoch_start:.2f}s")
        
                    
        torch.save(generator.state_dict(), os.path.join(CHECKPOINT_DIR, "latest_G.pth"))
        if epoch % 5 == 0:
            torch.save({
                'epoch': epoch,
                'G_state_dict': generator.state_dict(),
                'D_state_dict': discriminator.state_dict(),
            }, os.path.join(CHECKPOINT_DIR, f"checkpoint_epoch_{epoch}.pth"))

    print(f"V2 Training finished in {time.time() - start_time:.2f}s")

if __name__ == "__main__":
    train_v2_physics()
