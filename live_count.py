import cv2
import torch
from PIL import Image
from torchvision import transforms
from models import vgg19

print("Loading DM-Count model...")

device = torch.device("cpu")

model = vgg19()

model.load_state_dict(
    torch.load(
        "pretrained_models/model_nwpu.pth",
        map_location=device
    )
)

model.eval()

print("Model Loaded Successfully")

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera not found")
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    img = Image.fromarray(rgb)

    inp = transforms.ToTensor()(img).unsqueeze(0)

    with torch.no_grad():
        density_map, _ = model(inp)

    count = int(density_map.sum().item())

    cv2.putText(
        frame,
        f"Occupancy: {count}",
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("DM-Count Live", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()