import os
import pickle
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import timm
from sklearn.preprocessing import LabelEncoder

BASE_PATH = "Downloads/ImgClassDevPhasePublic/"
output_path = "Downloads/Test.xlsx"
TRAIN_IMG_DIR = os.path.join(BASE_PATH, "Trains")
TEST_IMG_DIR  = os.path.join(BASE_PATH, "Tests")

TRAIN_LABEL_FILE = os.path.join(BASE_PATH, "Train.xlsx")

df = pd.read_excel(TRAIN_LABEL_FILE)

le = LabelEncoder()
df["label_id"] = le.fit_transform(df["label"])

pickle.dump(le, open("label_encoder.pkl", "wb"))

class MemeDataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = row['name']   # <-- correct column name

        img_path = os.path.join(self.img_dir, img_name)
        #img_path = os.path.join(self.img_dir, row.name)

        img = Image.open(img_path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        return img, torch.tensor(row.label_id, dtype=torch.long)

transform = transforms.Compose([
    transforms.Resize((300, 300)),
    transforms.ToTensor(),
])

train_dataset = MemeDataset(df, TRAIN_IMG_DIR, transform)

train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True,
    num_workers=4,
    pin_memory=True
)

class SingleLevelModel(nn.Module):
    def __init__(self, n_classes):
        super().__init__()

        self.backbone = timm.create_model(
            "efficientnet_b3",
            pretrained=True,
            num_classes=0
        )

        feat_dim = self.backbone.num_features
        self.head = nn.Linear(feat_dim, n_classes)

    def forward(self, x):
        feat = self.backbone(x)
        return self.head(feat)

device = "cuda" if torch.cuda.is_available() else "cpu"

model = SingleLevelModel(
    n_classes=len(le.classes_)
).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
loss_fn = nn.CrossEntropyLoss()

EPOCHS = 5

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for imgs, labels in train_loader:
        imgs = imgs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(imgs)
        loss = loss_fn(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {total_loss/len(train_loader):.4f}")

torch.save(model.state_dict(), "efficientnet_single_level.pth")

class TestDataset(Dataset):
    def __init__(self, img_dir, transform=None):
        self.imgs = sorted(os.listdir(img_dir))
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        name = self.imgs[idx]
        img_path = os.path.join(self.img_dir, name)

        img = Image.open(img_path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        return img, name

test_dataset = TestDataset(TEST_IMG_DIR, transform)

test_loader = DataLoader(
    test_dataset,
    batch_size=16,
    shuffle=False,
    num_workers=4
)

le = pickle.load(open("label_encoder.pkl", "rb"))

rows = []

model.eval()
with torch.no_grad():
    for imgs, names in test_loader:
        imgs = imgs.to(device)

        outputs = model(imgs)
        preds = outputs.argmax(1).cpu().numpy()

        for n, p in zip(names, preds):
            rows.append({
                "Image_name": n,
                "Level1": le.inverse_transform([p])[0]
            })

pd.DataFrame(rows).to_csv(output_path, index=False)

print(" Predictions saved to:", output_path)

