from contextlib import asynccontextmanager
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

# Global değişkenler
MODEL_PATH = "./benim_gpt_modelim"
generator = None

# --- YENİ KISIM BAŞLANGICI ---
# Lifespan (Ömür Döngüsü) Yöneticisi
@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. BAŞLATMA (Startup): Uygulama açılırken burası çalışır
    global generator
    print("🧠 Model yükleniyor (Lifespan ile)...")
    try:
        device = 0 if torch.cuda.is_available() else -1
        generator = pipeline(
            "text-generation", 
            model=MODEL_PATH, 
            tokenizer=MODEL_PATH,
            device=device 
        )
        print("✅ Model başarıyla yüklendi!")
    except Exception as e:
        print(f"❌ Model yüklenirken hata: {e}")
    
    yield  # <-- Uygulama burada çalışmaya başlar ve istekleri kabul eder
    
    # 2. KAPATMA (Shutdown): Uygulama durdurulurken burası çalışır (Temizlik için)
    print("🛑 Uygulama kapatılıyor, kaynaklar serbest bırakıldı.")
    # Burada gerekirse generator = None yapabilirsin veya veritabanı bağlantısını kesersin.
# --- YENİ KISIM BİTİŞİ ---

# FastAPI'yi lifespan parametresi ile başlatıyoruz
app = FastAPI(title="Benim Özel LLM API'm", lifespan=lifespan)

class PromptRequest(BaseModel):
    text: str
    max_length: int = 50
    temperature: float = 0.7

@app.post("/generate")
async def generate_text(request: PromptRequest):
    if not generator:
        raise HTTPException(status_code=500, detail="Model yüklenemedi.")

    try:
        results = generator(
            request.text,
            max_length=request.max_length,
            num_return_sequences=1,
            pad_token_id=generator.tokenizer.eos_token_id,
            
            # --- YENİ EKLENEN AYARLAR ---
            temperature=0.7,        # Yaratıcılık (Düşerse daha tutarlı olur)
            repetition_penalty=1.2, # Tekrar Cezası: Aynı kelimeyi kullanırsa puan kırar.
            no_repeat_ngram_size=2, # 2 kelimelik öbeklerin aynısını asla tekrar etme.
            top_k=50,               # Sadece en olası 50 kelime arasından seç (Saçmalamayı önler).
            top_p=0.95,             # (Nucleus Sampling) Kelime havuzunu daraltır.
            do_sample=True          # Rastgeleliği aktif et (Sürekli aynı şeyi demesin).
        )
        return {
            "input": request.text,
            "output": results[0]['generated_text'],
            "model_used": MODEL_PATH
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def read_root():
    return {"status": "LLM Servisi Ayakta 🚀"}