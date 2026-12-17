from pathlib import Path
from typing import Optional
import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).parent / "en_iyi_model.joblib"
bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
FEATURE_COLS = bundle["features"]

app = FastAPI(
    title="Sporcu Performans Tahmin API",
    description="19. Sporcu Performans Tahmini - MUSTAFA YUSUF DENİZLİ (363425026)",
    version="1.0.0",
)


class SporcuGirdisi(BaseModel):
    yas: float = Field(..., ge=15, le=50, example=24)
    boy_cm: float = Field(..., ge=140, le=230, example=182.0)
    kilo_kg: float = Field(..., ge=40, le=150, example=76.0)
    vo2_max: float = Field(..., ge=30, le=90, example=60.5)
    haftalik_antrenman_saati: float = Field(..., ge=0, le=45, example=16.0)
    antrenman_yogunlugu: float = Field(..., ge=1, le=10, example=8.2)
    dinlenme_nabzi: float = Field(..., ge=35, le=100, example=52.0)
    uyku_saati: float = Field(..., ge=3, le=12, example=8.0)
    gecmis_musabaka_puani: float = Field(..., ge=0, le=100, example=78.5)
    sakatlik_gun_sayisi: float = Field(..., ge=0, le=180, example=2.0)
    sporcu_ortalama_antrenman: Optional[float] = Field(None, example=15.5)


@app.get("/", response_class=HTMLResponse)
def ana_sayfa():
    html_path = Path(__file__).parent / "index.html"
    return html_path.read_text(encoding="utf-8")


@app.get("/health")
def saglik_kontrolu():
    return {
        "mesaj": "Sporcu Performans Tahmin API çalışıyor.",
        "kullanim": "POST /predict uç noktasına sporcu metriklerini gönderin.",
    }


@app.post("/predict")
def tahmin_et(veri: SporcuGirdisi):
    ort_antrenman = (
        veri.sporcu_ortalama_antrenman
        if veri.sporcu_ortalama_antrenman is not None
        else veri.haftalik_antrenman_saati
    )
    antrenman_verim_orani = (
        veri.haftalik_antrenman_saati * veri.antrenman_yogunlugu
    ) / veri.dinlenme_nabzi
    bmi = veri.kilo_kg / ((veri.boy_cm / 100.0) ** 2)

    satir = pd.DataFrame(
        [
            {
                "yas": veri.yas,
                "boy_cm": veri.boy_cm,
                "kilo_kg": veri.kilo_kg,
                "vo2_max": veri.vo2_max,
                "haftalik_antrenman_saati": veri.haftalik_antrenman_saati,
                "antrenman_yogunlugu": veri.antrenman_yogunlugu,
                "dinlenme_nabzi": veri.dinlenme_nabzi,
                "uyku_saati": veri.uyku_saati,
                "gecmis_musabaka_puani": veri.gecmis_musabaka_puani,
                "sakatlik_gun_sayisi": veri.sakatlik_gun_sayisi,
                "sporcu_ortalama_antrenman": ort_antrenman,
                "antrenman_verim_orani": antrenman_verim_orani,
                "bmi": bmi,
            }
        ]
    )[FEATURE_COLS]

    tahmin = float(model.predict(satir)[0])
    tahmin = round(max(0.0, min(100.0, tahmin)), 2)

    return {
        "tahmini_performans_skoru": tahmin,
        "hesaplanan_ozellikler": {
            "bmi": round(bmi, 2),
            "antrenman_verim_orani": round(antrenman_verim_orani, 3),
        },
    }
