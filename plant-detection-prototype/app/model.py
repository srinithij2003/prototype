import torch
import torch.nn as nn
import timm
from PIL import Image
import torchvision.transforms as T
import torch.nn.functional as F
import os

class StudentModel(nn.Module):
    """
    Replicated StudentModel architecture from training for perfect compatibility.
    """
    def __init__(self, model_name='tf_efficientnetv2_s', num_classes=17, dropout=0.2):
        super().__init__()
        self.backbone = timm.create_model(
            model_name,
            pretrained=False,
            features_only=True,
            out_indices=(1, 2, 3, 4),
            drop_rate=dropout
        )
        feature_info = self.backbone.feature_info
        self.feature_channels = feature_info.channels()
        last_channels = self.feature_channels[-1]
        
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(last_channels, num_classes)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        features_list = self.backbone(x)
        x_cls = features_list[-1]
        x_cls = self.global_pool(x_cls)
        x_cls = self.flatten(x_cls)
        x_cls = self.dropout(x_cls)
        logits = self.fc(x_cls)
        return logits

class MedKDNetPredictor:
    def __init__(self, checkpoint_path, num_classes=17):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_classes = num_classes
        
        # Initialize model with training architecture
        self.model = StudentModel(num_classes=num_classes)
        
        # Load weights
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            state_dict = checkpoint.get('model_state_dict', checkpoint)
            # Keys will now match naturally (backbone.*, fc.*)
            self.model.load_state_dict(state_dict)
        else:
            print(f"Warning: Checkpoint not found at {checkpoint_path}")
            
        self.model.to(self.device)
        self.model.eval()
        
        # Define preprocessing
        self.transform = T.Compose([
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # 17 Medicinal Plants
        self.classes = [
            'ARISTOLOCHIA_INDICA', 'CATHARANTHUS_ROSEUS', 'CHAMAECOUSTUS_CUSPIDATUS',
            'CINNAMOMUM', 'COLEUS_AMBOINICUS', 'ELETTERIA_CARDAMOMUM',
            'ELEPHARIS_MADERAS_PATEUSIS', 'FICUS_AURICULATA', 'JUSTICIA_ADHATODA',
            'MIMOSA_PUDICA', 'MYRISTICA_FRAGRANS', 'ORTHOSIPHON_ARISTATUS',
            'PERSEA', 'PIPER_BETLE', 'PIPER_LONGUM', 'SYZYGIUM_AROMATICUM',
            'TERMINALIA_BELLIRICA'
        ]

    @torch.no_grad()
    def predict(self, pil_image):
        img_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
        logits = self.model(img_tensor)
        probs = F.softmax(logits, dim=1)
        
        top_probs, top_indices = torch.topk(probs, 3, dim=1)
        
        top3 = []
        for i in range(3):
            top3.append({
                "class": self.classes[top_indices[0][i].item()],
                "prob": float(top_probs[0][i].item())
            })
            
        prediction = self.classes[top_indices[0][0].item()]
        confidence = float(top_probs[0][0].item())
        
        return prediction, confidence, top3
