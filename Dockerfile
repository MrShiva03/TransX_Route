# 1. Base OS: Ek lightweight Linux OS use karenge (Python 3.12 slim)
FROM python:3.12-slim

# 2. Container ke andar ek 'app' naam ka folder banayenge
WORKDIR /app

# 3. Requirements list copy karo
COPY requirements.txt .

# 4. Saare normal packages install karo
RUN pip install --no-cache-dir -r requirements.txt

# 5. Router ke liye lightweight CPU-only PyTorch install karo (Saves 2GB of space!)
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

# 6. Apna model (transx_nids_model.pth), model_arch.py, aur main.py copy karo
COPY . .

# 7. Router ka port 8000 open karo
EXPOSE 8000

# 8. Server start karne ki command
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]