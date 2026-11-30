from fastapi import FastAPI
from pydantic import BaseModel
import torch
import numpy as np
from model_arch import TransX_NIDS

app = FastAPI(title="TransX-NIDS Edge Gateway API")

# Setup device (CPU for router/laptop testing)
device = torch.device("cpu")

# Recreate model structure
model = TransX_NIDS(
    input_dim=82, d_model=64, n_heads=4, 
    num_layers=2, lstm_hidden=64, num_classes=4
).to(device)

# Load the trained brain (.pth)
model.load_state_dict(torch.load('transx_nids_model.pth', map_location=device, weights_only=True))
model.eval()

print("AI Security Model Loaded Successfully on Edge Gateway!")

# Data structure format that router will send
class NetworkTraffic(BaseModel):
    features: list  # This will expect our 82 features

# The Endpoint: This is where network data comes for inspection
@app.post("/predict")
def predict_traffic(traffic: NetworkTraffic):
    # Convert incoming data list to numpy, then to torch tensor
    # Expanding dimensions to simulate window size 1 (for real-time single packet inspection)
    data = np.array(traffic.features).reshape(1, 1, 82) 
    
    # We duplicate it to make a sequence of 10 to match our training window
    data_seq = np.repeat(data, 10, axis=1)
    
    tensor_data = torch.FloatTensor(data_seq).to(device)
    
    with torch.no_grad():
        output = model(tensor_data)
        _, predicted = torch.max(output.data, 1)
        
    class_mapping = {0: "BenignTraffic (Normal)", 1: "DDoS-ICMP_Flood", 2: "Mirai-greeth_flood", 3: "Recon-PortScan"}
    result = class_mapping.get(predicted.item(), "Unknown")
    
    status = "BLOCKED" if predicted.item() != 0 else "ALLOWED"
    
    return {"Action": status, "Detection": result}