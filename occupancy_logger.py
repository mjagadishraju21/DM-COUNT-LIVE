import cv2
import time
import torch
from PIL import Image
from torchvision import transforms
from models import vgg19

print("Loading DM-Count...")

device = torch.device("cpu")

model = vgg19()

model.load_state_dict(
    torch.load(
        "pretrained_models/model_nwpu.pth",
        map_location=device
    )
)

model.eval()

print("Model Loaded")

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera Error")
        continue

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    img = Image.fromarray(rgb)

    inp = transforms.ToTensor()(img).unsqueeze(0)

    with torch.no_grad():
        density_map, _ = model(inp)

    count = int(density_map.sum().item())

    print(
        time.strftime("%Y-%m-%d %H:%M:%S"),
        " Occupancy:",
        count
    )

    time.sleep(10)