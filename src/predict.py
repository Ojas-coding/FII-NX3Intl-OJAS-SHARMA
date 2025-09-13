from model import model as build_model
from torchvision import transforms
from PIL import Image
import torch

def predict_image(image_path, model_path="model/project.pth", class_names=["clean", "dirty"]):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    img = transform(Image.open(image_path).convert("RGB")).unsqueeze(0)

    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()

    with torch.no_grad():
        output = model(img)
        _, predicted = torch.max(output, 1)
        return class_names[predicted.item()]

if __name__ == "__main__":
    img_path = "assets/examples/clean_example.jpg"
    prediction = predict_image(img_path, model_path="model/project.pth", class_names=["clean", "dirty"])
    print(f"The water is {prediction}")