import streamlit as st
import requests
import json

# --- SAYFA AYARLARI ---
st.set_page_config(
    page_title="Benim AI Asistanım",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 Yerli ve Milli LLM Chatbot")
st.markdown("*Bu asistan, kendi eğittiğimiz GPT-2 modelini kullanmaktadır.*")

# --- YAN PANEL (SIDEBAR) AYARLARI ---
with st.sidebar:
    st.header("⚙️ Model Ayarları")
    # Kullanıcının modelin yaratıcılığını kontrol etmesini sağlıyoruz
    temperature = st.slider("Yaratıcılık (Temperature)", 0.1, 1.0, 0.7, 0.1)
    max_length = st.slider("Maksimum Kelime", 10, 200, 50, 10)
    
    st.divider()
    st.info("Not: Model sadece eğitildiği metinleri bilir. Genel kültür sorularına cevap veremeyebilir.")

# --- SOHBET GEÇMİŞİ (SESSION STATE) ---
# Streamlit her tıkta kodu baştan çalıştırır. 
# Mesajların kaybolmaması için onları hafızada (Session State) tutmalıyız.
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- GEÇMİŞ MESAJLARI EKRANA YAZDIR ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- KULLANICI GİRİŞİ ---
if prompt := st.chat_input("Bir şeyler yazın... (Örn: Yazılım dünyası)"):
    # 1. Kullanıcının mesajını ekrana bas ve hafızaya ekle
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 2. Backend'e (FastAPI) İstek At
    with st.chat_message("assistant"):
        message_placeholder = st.empty() # Cevap gelene kadar bekleyecek alan
        message_placeholder.markdown("Thinking... ⏳")
        
        try:
            # FastAPI sunucumuzun adresi
            api_url = "http://127.0.0.1:8000/generate"
            
            payload = {
                "text": prompt,
                "max_length": max_length,
                "temperature": temperature
            }
            
            # POST isteği gönderiyoruz
            response = requests.post(api_url, json=payload)
            
            if response.status_code == 200:
                result = response.json()
                bot_response = result["output"]
                
                # Model bazen girdiyi de tekrar eder, sadece yeni kısmı almak isteyebilirsin
                # Ama şimdilik ham halini gösterelim.
                message_placeholder.markdown(bot_response)
                
                # Cevabı hafızaya ekle
                st.session_state.messages.append({"role": "assistant", "content": bot_response})
            else:
                message_placeholder.error(f"Hata: {response.status_code}")
                
        except Exception as e:
            message_placeholder.error(f"Bağlantı Hatası: {e}")
            st.error("Backend sunucusu (main.py) çalışıyor mu? Kontrol et.")