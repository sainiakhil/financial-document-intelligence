import os
from transformers import LayoutLMv3Processor
from dotenv import load_dotenv

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")

processor = LayoutLMv3Processor.from_pretrained("microsoft/layoutlmv3-base", apply_ocr=False)
processor.push_to_hub("Akky3/layoutlmv3-cord-financial", token=HF_TOKEN)
