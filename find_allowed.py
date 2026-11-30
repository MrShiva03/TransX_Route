import torch
import json
from main import model

model.eval()

# 1000 baar random data test karke ALLOWED (0) wala dhoondhega
for i in range(1000):
    x = torch.randn(1, 1, 82)  # 3D shape for LSTM
    with torch.no_grad():
        pred = torch.argmax(model(x), dim=1).item()
    if pred == 0:
        data = {"features": [round(val, 2) for val in x[0, 0].tolist()]}
        print("\nALLOWED DATA MIL GAYA! Ise copy kar lo:\n")
        print(json.dumps(data))
        break