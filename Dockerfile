# Using a lightweight version of Python
FROM python:3.10-slim

# Setting up the work folder inside the container
WORKDIR /app

# Installing the basic system requirements for OpenCV to function
RUN apt-get update && apt-get install -y libgl1 libglib2.0-0 libsm6 libxext6 libxrender-dev && rm -rf /var/lib/apt/lists/*

# Copy and install the libraries file
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project files
COPY . .

# Expose the port for the Backend
EXPOSE 8000

# API operation
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]