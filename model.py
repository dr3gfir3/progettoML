import torch
import torch.nn as nn
import torch.nn.functional as F

class UNetGenerator(nn.Module):
    def __init__(self, in_channels=6, out_channels=6):
        super(UNetGenerator, self).__init__()
        
                 
        self.enc1 = self.conv_block(in_channels, 64)
        self.enc2 = self.conv_block(64, 128)
        self.enc3 = self.conv_block(128, 256)
        self.enc4 = self.conv_block(256, 512)
        self.enc5 = self.conv_block(512, 1024) 
        
                    
        self.bottleneck = self.conv_block(1024, 1024)
        
                                    
        self.dec_conv5 = self.build_dec_conv(1024 + 1024, 512)
        self.dec_conv4 = self.build_dec_conv(512 + 512, 256)
        self.dec_conv3 = self.build_dec_conv(256 + 256, 128)
        self.dec_conv2 = self.build_dec_conv(128 + 128, 64)
        self.dec_conv1 = self.build_dec_conv(64 + 64, 64)
        
        self.final = nn.Conv2d(64, out_channels, kernel_size=1) 
        self.act = nn.ReLU() 

        self.pool = nn.MaxPool2d(2)

    def conv_block(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )
    
    def build_dec_conv(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
                 
        e1 = self.enc1(x)
        p1 = self.pool(e1)
        
        e2 = self.enc2(p1)
        p2 = self.pool(e2)
        
        e3 = self.enc3(p2)
        p3 = self.pool(e3)
        
        e4 = self.enc4(p3)
        p4 = self.pool(e4)
        
        e5 = self.enc5(p4)
        p5 = self.pool(e5)
        
        b = self.bottleneck(p5)
        
                                      
        d5 = F.interpolate(b, scale_factor=2, mode='bilinear', align_corners=True)
        d5 = torch.cat([d5, e5], dim=1)
        d5 = self.dec_conv5(d5)
        
        d4 = F.interpolate(d5, scale_factor=2, mode='bilinear', align_corners=True)
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.dec_conv4(d4)
        
        d3 = F.interpolate(d4, scale_factor=2, mode='bilinear', align_corners=True)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec_conv3(d3)
        
        d2 = F.interpolate(d3, scale_factor=2, mode='bilinear', align_corners=True)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec_conv2(d2)
        
        d1 = F.interpolate(d2, scale_factor=2, mode='bilinear', align_corners=True)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec_conv1(d1)
        
        out = self.final(d1)
        return self.act(out)

class PatchGANDiscriminator(nn.Module):
    def __init__(self, in_channels=12):                            
        super(PatchGANDiscriminator, self).__init__()
        
        def discriminator_block(in_filters, out_filters, normalization=True):
            layers = [nn.Conv2d(in_filters, out_filters, 4, stride=2, padding=1)]
            if normalization:
                layers.append(nn.InstanceNorm2d(out_filters))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *discriminator_block(in_channels, 64, normalization=False),
            *discriminator_block(64, 128),
            *discriminator_block(128, 256),
            *discriminator_block(256, 512),
            nn.ZeroPad2d((1, 0, 1, 0)),
            nn.Conv2d(512, 1, 4, padding=1, bias=False)
        )

    def forward(self, img_A, img_B):
                                                           
        img_input = torch.cat((img_A, img_B), 1)
        return self.model(img_input)
