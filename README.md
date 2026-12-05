# ATP Turnuva Rotası Optimizasyonu

## Çalıştırma
Python 3.9–3.13 gerekir (sabitlenen `numpy` sürümü 3.14'ü desteklemez).

1. Kurulum: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`
2. Ham veriyi indir: [data/README.md](data/README.md) içindeki "Download" komutlarını repo kökünde çalıştır. Ham veri repoda yoktur; bu adım olmadan sonraki ikisi hata verir.
3. Sonuçları üret: `make all` (birkaç dakika; çıktılar `data/processed/` ve `reports/`)
4. Testler: `make test`
5. Büyük sentetik örnekler deneyi (yaklaşık 35 dakika): `make scaling` → `reports/scaling.csv`

## Atıf ve lisans
Maç ve sıralama verisi: [Jeff Sackmann / Tennis Abstract](https://github.com/JeffSackmann), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); arşiv aynası [Aneeshers/tennis-sackmann-archive](https://github.com/Aneeshers/tennis-sackmann-archive). Ondan türetilen `data/processed/expected_points.csv` aynı lisansla paylaşılır.

Projenin tamamı (kod ve sonuçlar) aynı lisansla paylaşılır: bkz. `LICENSE`. Ticari kullanım yoktur.
