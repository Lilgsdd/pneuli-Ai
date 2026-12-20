FROM python:3.10-slim

# Install library sistem yang dibutuhkan OpenCV
RUN apt-get update && apt-get install -y     libgl1     libglib2.0-0     && rm -rf /var/lib/apt/lists/*

# Set folder kerja
WORKDIR /app

# Copy dan install requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy seluruh kode proyek
COPY . .

# Jalankan server Django di port 7860 (standar wajib Hugging Face Spaces)
EXPOSE 7860
CMD ["python", "manage.py", "runserver", "0.0.0.0:7860"]
