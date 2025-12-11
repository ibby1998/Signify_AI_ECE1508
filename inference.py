import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights, swin_t, Swin_T_Weights
from PIL import Image

# Gesture class names
CLASS_NAMES = [
    'call', 'dislike', 'fist', 'four', 'like', 'mute', 'ok', 'one', 'palm',
    'peace', 'peace_inverted', 'rock', 'stop', 'stop_inverted', 'three',
    'three2', 'two_up', 'two_up_inverted'
]

# Image normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# Model Definitions
class BasicBlock(nn.Module):
    """Basic residual block for ResNet-18"""
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return self.relu(out)


class ResNet18(nn.Module):
    """ResNet-18 architecture"""
    def __init__(self, num_classes=18):
        super().__init__()
        self.in_channels = 64
        
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.layer1 = self._make_layer(BasicBlock, 64, 2, stride=1)
        self.layer2 = self._make_layer(BasicBlock, 128, 2, stride=2)
        self.layer3 = self._make_layer(BasicBlock, 256, 2, stride=2)
        self.layer4 = self._make_layer(BasicBlock, 512, 2, stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels, kernel_size=1,
                         stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        
        layers = [block(self.in_channels, out_channels, stride, downsample)]
        self.in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))
        
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


class ViTTiny(nn.Module):
    """Vision Transformer Tiny"""
    def __init__(self, num_classes=18, image_size=224, patch_size=16, 
                 dim=192, depth=12, heads=3, mlp_dim=768):
        super().__init__()
        assert image_size % patch_size == 0
        self.patch_size = patch_size
        self.image_size = image_size
        num_patches = (image_size // patch_size) ** 2
        patch_dim = 3 * patch_size * patch_size
        
        self.patch_embed = nn.Linear(patch_dim, dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, dim))
        self.dropout = nn.Dropout(0.1)
        
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleDict({
                "norm1": nn.LayerNorm(dim),
                "attn": nn.MultiheadAttention(dim, num_heads=heads, batch_first=True),
                "norm2": nn.LayerNorm(dim),
                "mlp": nn.Sequential(
                    nn.Linear(dim, mlp_dim),
                    nn.GELU(),
                    nn.Linear(mlp_dim, dim)
                )
            }))
        
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x):
        B, C, H, W = x.shape
        p = self.patch_size
        patches = x.unfold(2, p, p).unfold(3, p, p)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(B, -1, 3 * p * p)
        tokens = self.patch_embed(patches)
        
        cls_tokens = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat((cls_tokens, tokens), dim=1)
        tokens = tokens + self.pos_embed
        tokens = self.dropout(tokens)
        
        for blk in self.layers:
            x_res = tokens
            tokens = blk["norm1"](tokens)
            attn_out, _ = blk["attn"](tokens, tokens, tokens)
            tokens = x_res + attn_out
            
            x_res = tokens
            tokens = blk["norm2"](tokens)
            tokens = x_res + blk["mlp"](tokens)
        
        tokens = self.norm(tokens)
        return self.head(tokens[:, 0])


class ConvNeXtModel(nn.Module):
    """ConvNeXt Tiny wrapper"""
    def __init__(self, num_classes=18):
        super().__init__()
        weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        self.backbone = convnext_tiny(weights=weights)
        in_features = self.backbone.classifier[2].in_features
        self.backbone.classifier[2] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


class SwinModel(nn.Module):
    """Swin Transformer Tiny wrapper"""
    def __init__(self, num_classes=18):
        super().__init__()
        weights = Swin_T_Weights.IMAGENET1K_V1
        self.backbone = swin_t(weights=weights)
        in_features = self.backbone.head.in_features
        self.backbone.head = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


# Inference Functions
def load_model(model_name, checkpoint_path, device='cuda'):
    """Load model with checkpoint weights"""
    model_name = model_name.lower()
    
    if model_name == 'resnet18':
        model = ResNet18(num_classes=18)
    elif model_name == 'vit':
        model = ViTTiny(num_classes=18)
    elif model_name == 'convnext':
        model = ConvNeXtModel(num_classes=18)
    elif model_name == 'swin':
        model = SwinModel(num_classes=18)
    else:
        raise ValueError(f"Unknown model: {model_name}. Choose from: resnet18, vit, convnext, swin")
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint)
    model = model.to(device)
    model.eval()
    
    print(f"✓ Loaded {model_name} model from {checkpoint_path}")
    return model


def preprocess_image(image_path):
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])
    
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0)  # Add batch dimension
    
    return image_tensor, image


def predict(model, image_tensor, device='cuda', top_k=5):
    image_tensor = image_tensor.to(device)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)
        
    # Get top-k predictions
    top_probs, top_indices = torch.topk(probabilities, top_k)
    
    results = []
    for prob, idx in zip(top_probs[0], top_indices[0]):
        results.append({
            'class': CLASS_NAMES[idx],
            'probability': prob.item()
        })
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Signify.AI Hand Gesture Recognition')
    parser.add_argument('--model', type=str, required=True,
                       choices=['resnet18', 'vit', 'convnext', 'swin'],
                       help='Model architecture')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint (.pt file)')
    parser.add_argument('--image', type=str, required=True,
                       help='Path to input image')
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'],
                       help='Device to run inference on')
    parser.add_argument('--top-k', type=int, default=5,
                       help='Number of top predictions to display')
    
    args = parser.parse_args()
    
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU instead")
        args.device = 'cpu'
    
    print(f"\n{'='*60}")
    print(f"Signify.AI - Hand Gesture Recognition")
    print(f"{'='*60}\n")
    
    # Load model
    model = load_model(args.model, args.checkpoint, args.device)
    
    # Load and preprocess image
    print(f"Loading image: {args.image}")
    image_tensor, original_image = preprocess_image(args.image)
    
    # Run inference
    print(f"Running inference on {args.device.upper()}...")
    predictions = predict(model, image_tensor, args.device, args.top_k)
    
    # Display results
    print(f"\n{'='*60}")
    print(f"Predictions (Top {args.top_k}):")
    print(f"{'='*60}\n")
    
    for i, pred in enumerate(predictions, 1):
        bar = '█' * int(pred['probability'] * 50)
        print(f"{i}. {pred['class']:20s} {pred['probability']*100:5.2f}% {bar}")
    
    print(f"\n{'='*60}")
    print(f"Top prediction: {predictions[0]['class']} ({predictions[0]['probability']*100:.2f}%)")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
