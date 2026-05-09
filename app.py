import torch
import numpy as np
from PIL import Image, ImageOps
from torchvision import transforms
from model import create_model
import tkinter as tk
from tkinter import filedialog, messagebox
import matplotlib.pyplot as plt

def predict_digit(img_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = create_model().to(device)
    model.load_state_dict(torch.load('mnist_model.pth', map_location=device))
    model.eval()
    
    transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
    ])
    
    img = Image.open(img_path).convert('L')  # Convert 
    
    img_array = np.array(img)
    if np.mean(img_array) > 128:
        img = ImageOps.invert(img)
    
    img_tensor = transform(img)
    img_tensor = (img_tensor - 0.5) / 0.5  # Normalize 
    img_tensor = img_tensor.unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        predicted = torch.argmax(outputs, 1).item()
        confidence = probabilities[0][predicted].item() * 100
        
        print(f"\n--- Prediction for {img_path} ---")
        for i in range(10):
            print(f"Digit {i}: {probabilities[0][i].item()*100:.2f}%")
    
    return predicted, confidence

def select_and_predict():
    file_path = filedialog.askopenfilename(
        title="Select a handwritten digit image",
        filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp")]
    )
    
    if not file_path:
        return
    
    try:
        digit, confidence = predict_digit(file_path)
        result = f"Predicted Digit: {digit}\nConfidence: {confidence:.2f}%"
        messagebox.showinfo("Prediction Result", result)
    except Exception as e:
        messagebox.showerror("Error", f"Prediction failed: {str(e)}")

if __name__ == "__main__":
    root = tk.Tk()
    root.title("MNIST Digit Recognizer")
    root.geometry("400x200")
    root.configure(bg='#1e1e1e')
    
    title = tk.Label(root, text="MNIST Digit Recognition", font=("Arial", 18, "bold"), fg="white", bg="#1e1e1e")
    title.pack(pady=20)
    
    desc = tk.Label(root, text="Select a 28x28 image of a handwritten digit\n(White digit on black background OR Black on white)", font=("Arial", 11), fg="#cccccc", bg="#1e1e1e")
    desc.pack(pady=10)
    
    btn = tk.Button(root, text="📁 Select Image", command=select_and_predict, font=("Arial", 14), bg="#007acc", fg="white", padx=20, pady=10, cursor="hand2")
    btn.pack(pady=30)
    
    root.mainloop()