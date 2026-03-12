#!/usr/bin/env python3
"""Script para listar modelos disponíveis do Google Generative AI"""
import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

# Configurar API key
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    print("❌ GOOGLE_API_KEY não configurada!")
    exit(1)

genai.configure(api_key=api_key)

print("📋 Modelos disponíveis do Google Generative AI:\n")
print("=" * 80)

for model in genai.list_models():
    print(f"\n🔹 Nome: {model.name}")
    print(f"   Display Name: {model.display_name}")
    print(f"   Métodos suportados: {model.supported_generation_methods}")
    print("-" * 80)
