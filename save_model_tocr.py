# Buat file baru misal: redownload_model.py
from transformers import VisionEncoderDecoderModel, TrOCRProcessor

model = VisionEncoderDecoderModel.from_pretrained("nabnabb/trocr-platnomor-finetuned")
processor = TrOCRProcessor.from_pretrained("nabnabb/trocr-platnomor-finetuned")

model.save_pretrained("trocr_local")
processor.save_pretrained("trocr_local")
print("✅ Model berhasil disimpan ulang")