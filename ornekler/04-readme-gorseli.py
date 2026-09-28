"""README görseli: yanlış kurulan çapraz doğrulama sahte başarı üretir.

Sayılar 03-sizinti-karsilastirmasi.py'nin kendi deneylerinden gelir: o
dosyanın fonksiyonları çalıştırılır, sonuçları yakalanır, görsele elle
yazılmış rakam girmez.

    pip install matplotlib
    python ornekler/04-readme-gorseli.py     # docs/sizinti-sahte-basari.png
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOK = Path(__file__).resolve().parents[1]
CIKTI = KOK / "docs" / "sizinti-sahte-basari.png"

tanim = importlib.util.spec_from_file_location(
    "sizinti", KOK / "ornekler" / "03-sizinti-karsilastirmasi.py")
sizinti = importlib.util.module_from_spec(tanim)
tanim.loader.exec_module(sizinti)

sonuclar: list[tuple[float, float]] = []
sizinti.karsilastir = lambda yanlis, dogru, birim="": sonuclar.append((yanlis, dogru))
with contextlib.redirect_stdout(io.StringIO()):
    sizinti.ozellik_secimi_sizintisi()
    sizinti.grup_sizintisi()

paneller = [
    ("Özellik seçimi sızıntısı",
     "Veri tamamen rastgele: dürüst cevap %50 olmalı", sonuclar[0], 0.5),
    ("Grup sızıntısı",
     "Aynı kişinin ölçümleri hem eğitimde hem testte", sonuclar[1], None),
]

fig, eksenler = plt.subplots(1, 2, figsize=(10, 5.2), dpi=128)
for eksen, (baslik, alt, (yanlis, dogru), sans) in zip(eksenler, paneller):
    cubuklar = eksen.bar(["Sızıntılı\nkurulum", "Doğru\nkurulum"], [yanlis, dogru],
                         color=["#dc2626", "#2563eb"], width=0.55)
    for cubuk, deger in zip(cubuklar, [yanlis, dogru]):
        eksen.text(cubuk.get_x() + cubuk.get_width() / 2, deger + 0.02, f"%{deger * 100:.0f}",
                   ha="center", fontsize=15, fontweight="bold")
    if sans is not None:
        eksen.axhline(sans, color="#6b7280", linestyle="--", linewidth=1)
        eksen.text(0.5, sans - 0.05, "yazı-tura", color="#6b7280", fontsize=10, ha="center")
    eksen.set_ylim(0, 1.12)
    eksen.set_yticks([])
    for kenar in ("top", "right", "left"):
        eksen.spines[kenar].set_visible(False)
    eksen.tick_params(axis="x", labelsize=12, length=0)
    eksen.set_title(baslik, fontsize=14, fontweight="bold", loc="left", pad=22)
    eksen.text(0, 1.03, alt, transform=eksen.transAxes, fontsize=10.5, color="#4b5563")

fig.suptitle("Doğrulama yanlış kurulunca model olmayan başarıyı raporluyor",
             fontsize=16, fontweight="bold", x=0.05, ha="left", y=0.98)
fig.text(0.05, 0.02, "Doğruluk, 5 katlı çapraz doğrulama. Kaynak: ornekler/03-sizinti-karsilastirmasi.py",
         fontsize=9.5, color="#6b7280")
fig.subplots_adjust(left=0.05, right=0.97, top=0.80, bottom=0.14, wspace=0.18)

CIKTI.parent.mkdir(exist_ok=True)
fig.savefig(CIKTI, facecolor="white")
for (baslik, _, (yanlis, dogru), _) in paneller:
    print(f"{baslik:28s} sızıntılı={yanlis:.4f}  doğru={dogru:.4f}")
print(f"yazıldı: {CIKTI}")
