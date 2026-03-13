import google.generativeai as genai
import os

# Configure your key
genai.configure(api_key="AIzaSyDJyR6AhNbv9MLLtK8HfG4wOftmvCbKMSA")

# List all available models
for m in genai.list_models():
    print(f"Model Name: {m.name}")
    print(f"Display Name: {m.display_name}")
    print(f"Supported Methods: {m.supported_generation_methods}\n")