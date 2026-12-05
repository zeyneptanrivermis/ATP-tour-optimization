# Kaynak kaydı (çalışma notu)

Neyi kimden aldık, makalede nerede atıf verilecek. Anahtarlar `references.bib` içindeki girişlerdir.

## Veri ve kurallar
| Ne aldık | Kimden | Anahtar | Makalede yeri |
|---|---|---|---|
| Maç sonuçları, sıralamalar, oyuncu listesi | Jeff Sackmann / Tennis Abstract (arşiv aynasından) | `sackmann` | Veri |
| Puan tabloları, sayma kuralı, commitment tanımı | ATP 2025 Rulebook | `atp2025rulebook` | Model, Veri |
| Yıl içi kural değişiklikleri (referans) | ATP 20 Mayıs 2025 belgesi | `atp2025changes` | Veri |
| 2025 turnuva takvimi | ATP takvim PDF'i | `atp2025calendar` | Veri |
| Şehir koordinatlarının kontrolü | Open-Meteo geocoding; altındaki veri GeoNames | `openmeteo`, `geonames` | Veri |

Koordinatlar ve başkent tablosu elle (yapay zekâ yardımıyla) girildi. Maliyet varsayımlarının kaynağı yoktur; makalede "varsayım" diye yazılır.

## Yöntem ve yazılım
| Ne | Anahtar | Makalede yeri |
|---|---|---|
| Yönlendirme ve kısıtlı yol literatürü | `golden1987`, `vansteenwegen2011`, `gunawan2016`, `feillet2005`, `irnich2005`, `pugliese2013`, `kolen2007` | İlgili çalışmalar |
| Spor çizelgeleme | `kendall2010`, `easton2001` | İlgili çalışmalar |
| Tenis turnuva seçimi | `meier2025`, `dubois2009` | İlgili çalışmalar, Tartışma |
| Greedy oran kuralının kökeni (sırt çantası) | `dantzig1957` | Yöntem |
| Simulated annealing | `kirkpatrick1983` | Yöntem |
| HiGHS çözücüsü | `huangfu2018` | Yöntem |
| Haversine mesafesi | `robusto1957` | Model |
| Jaccard benzerliği | `jaccard1912` | Duyarlılık |
| Spearman sıra korelasyonu | `spearman1904` | 2025 sınaması |
| NumPy, pandas, Matplotlib, pytest | `harris2020`, `mckinney2010`, `hunter2007`, `pytest` | Uygulama |
| Oyuncuya özel tahmin (gelecek çalışma) | `klaassen2001`, `kovalchik2016` | Sınırlılıklar |

`dantzig1957`, `robusto1957`, `jaccard1912`, `spearman1904` yöntemin adını taşıyan asıl kaynaklardır; tam metinleri okunmadı.

## Meier 2025 ile ilişki
- Bizim model ve kod, bu tez taramada bulunmadan (5 Aralık 2026) önce yazıldı. Karar değişkenleri benzer; makalede bu açıkça söylenir.
- Tezden bir fikir alınırsa (rota haritası, güzergâh tablosu, km karşılaştırması, "puan savunma" sınırlılığı) alındığı yerde `meier2025` atfı verilir.
- Tezin haversine için gösterdiği kaynak da Robusto 1957'dir.

## Bakıldı, kullanılmadı (makalede atıf yok)
| Ne | Neden |
|---|---|
| GitHub: Sebastiandeklerk/Tennis-Tournament-Prediction-and-Ranking-Optimisation | Yalnız arama özetinde görüldü, kodu açılmadı |
| arXiv 2106.09627 (turnuva programı ve yorgunluk) | Tenisle ilgili değil |
| arXiv 2512.16865 (orienteering 2025 taraması) | Yalnız arama özetinde görüldü; ön baskı |
| CEU 2012 iktisat tezi, PLOS ONE 2024 ATP maç istatistikleri | Yalnız arama özetinde görüldü |

Bu listeden bir bilgi makaleye girerse kaynak önce okunur, sonra atıf verilir.

## Yapay zekâ kullanımı (beyan taslağı, öğrenci kontrol edecek)
> AI tools were used substantially in this project. Claude (Anthropic, through Claude Code) was used to write and test code, run experiments, search and check literature, and draft text and documentation. [Other AI tools] were used to review the work. The author chose the problem and the scope, made the modelling decisions, checked the results and is responsible for the content.

Göndermeden önce: `[Other AI tools]` yerine kullandığın araçların adlarını yaz; cümlelerin gerçekten yaptıklarınla uyuştuğunu kontrol et ("checked the results" dahil).
