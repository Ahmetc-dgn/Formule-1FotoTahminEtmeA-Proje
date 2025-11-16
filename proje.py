import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as transforms
import pandas as pd
import os
import pyodbc
import warnings
from skimage import io
import numpy as np

warnings.filterwarnings("ignore")

class Veri(Dataset):
    def __init__(self, connection_string, sql_query, root_dir, transform=None, annotations=None):
        if annotations is not None:  
            self.annotations = annotations
        else:
            conn = pyodbc.connect(connection_string)
            self.annotations = pd.read_sql_query(sql_query, conn)
            conn.close()

        self.root_dir = root_dir
        self.transform = transform

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, index):
        img_name = self.annotations.iloc[index, 0]
        img_path = os.path.join(self.root_dir, img_name)

        try:
            image = io.imread(img_path)
            if len(image.shape) == 2:
                image = np.stack([image, image, image], axis=-1)
            elif image.shape[2] == 4:
                image = image[:, :, :3]
        except FileNotFoundError:
            print(f"Uyarı: Görüntü dosyası bulunamadı: {img_path}. Bu örnek atlanıyor.")
            return torch.zeros(3, 28, 28), -1

        label = int(self.annotations.iloc[index, 1])

        if self.transform:
            image = self.transform(image)

        return image, label

veri_artirma_train = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((28, 28)),
    transforms.RandomRotation(degrees=15),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

transform_test = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

connection_string = (
    "DRIVER={ODBC Driver 17 for SQL Server};"
    "SERVER=localhost\\SQLEXPRESS;"
    "DATABASE=VeriSeti;"
    "UID=ahmet;"
    "PWD=1234;"
)

sql_query = "SELECT image_name, label FROM Etiketler"

conn_initial = pyodbc.connect(connection_string)
full_annotations = pd.read_sql_query(sql_query, conn_initial)
conn_initial.close()

dummy_dataset = Veri(
    connection_string=connection_string,
    sql_query=sql_query,
    root_dir=r"proje_klasoru/images",
    transform=None,
    annotations=full_annotations
)

train_size = 200
test_size = len(dummy_dataset) - train_size
train_indices, test_indices = random_split(dummy_dataset, [train_size, test_size])

train_actual_indices = train_indices.indices
test_actual_indices = test_indices.indices

train_dataset = Veri(
    connection_string=connection_string,
    sql_query=sql_query,
    root_dir=r"proje_klasoru/images",
    transform=veri_artirma_train,
    annotations=full_annotations.iloc[train_actual_indices].reset_index(drop=True)
)

test_dataset = Veri(
    connection_string=connection_string,
    sql_query=sql_query,
    root_dir=r"proje_klasoru/images",
    transform=transform_test,
    annotations=full_annotations.iloc[test_actual_indices].reset_index(drop=True)
)

train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=2, shuffle=False)

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=8, kernel_size=3)
        self.conv2 = nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3)
        self.pool = nn.MaxPool2d(2)
        self.act = nn.ELU()
        self.fc1 = nn.Linear(16 * 5 * 5, 100)
        self.fc2 = nn.Linear(100, 50)
        self.fc3 = nn.Linear(50, 4)

    def forward(self, x):
        x = self.act(self.conv1(x))
        x = self.pool(x)
        x = self.act(self.conv2(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        x = self.fc3(x)
        return x

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Net().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

num_epochs = 10
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        valid_indices = labels != -1
        if valid_indices.sum() == 0:
            continue

        images = images[valid_indices].to(device)
        labels = labels[valid_indices].to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss:.4f}")

def test_model(model, test_loader, criterion, device):
    model.eval()
    correct_test = 0
    total_test = 0
    test_loss = 0.0

    with torch.no_grad():
        for images, labels in test_loader:
            valid_indices = labels != -1
            if valid_indices.sum() == 0:
                continue

            images = images[valid_indices].to(device)
            labels = labels[valid_indices].to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)
            test_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            total_test += labels.size(0)
            correct_test += (predicted == labels).sum().item()

    avg_test_loss = test_loss / len(test_loader) if len(test_loader) > 0 else 0
    test_accuracy = 100 * correct_test / total_test if total_test > 0 else 0

    return test_accuracy, avg_test_loss

test_accuracy, avg_test_loss = test_model(model, test_loader, criterion, device)
print(f'\nTest Doğruluğu: {test_accuracy:.2f}%')
print(f'Ortalama Test Kaybı: {avg_test_loss:.4f}')

torch.save(model, "Örenk_model")
torch.save(model.state_dict(), "Örnek_model")
