import torch
from PIL import Image
from torchvision import transforms
from models import vgg19

print("Loading model...")

device = torch.device("cpu")

model = vgg19()

model.load_state_dict(
    torch.load(
        "pretrained_models/model_nwpu.pth",
        map_location=device
    )
)

model.eval()

print("Model loaded.")

image_path = "test.png"

img = Image.open(image_path).convert("RGB")

print("Image Size:", img.size)

inp = transforms.ToTensor()(img).unsqueeze(0)

with torch.no_grad():
    density_map, _ = model(inp)

count = density_map.sum().item()

print("Estimated Occupancy:", round(count))