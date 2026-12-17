# Bağ Yaprağı Hastalıklarının Sınıflandırılması

PyTorch ve EfficientNet-B0 ile bağ yaprağı fotoğraflarını sınıflandıran bir bilgisayarlı görü projesi. Derlenmiş bir veri setinde eğitilen modelin bağımsız saha fotoğraflarına ne ölçüde genellenebildiğini inceler.

## Sınıflar

| Veri klasörü | Yaprak durumu |
| --- | --- |
| `downy_mildew` | Mildiyö |
| `erineum_mite` | Bağ yaprak uyuzu (erineum akarı zararı) |
| `healthy` | Sağlıklı yaprak |
| `powdery_mildew` | Külleme |

## Temmuz 2026 temel model sonuçları

| Veri bölümü | Doğruluk | Makro F1 |
| --- | ---: | ---: |
| Test (638 görüntü) | %90,60 | 0,9047 |
| Doğrulama (en iyi eğitim turu) | — | 0,8955 |

Makro F1, her sınıfa eşit ağırlık verir. Arşivlenen saha değerlendirmelerinde makro F1 yaklaşık 0,35–0,38 aralığında kaldı. Modelin fotoğrafın kompozisyonuna duyarlılığını incelemek için en-boy oranını koruyan dolgu ve rastgele arka plan deneyleri de yapıldı. Ayrıntılar [değerlendirme notlarında](docs/evaluation.md).

## Eğitim ve değerlendirme

Python 3.11 veya 3.12 kullanın. Depodaki eğitim akışı, iki aşamalı aktarım öğrenmesi yöntemini yeniden kurar. Komutları çalıştırmak için etiketli görüntüleri aşağıdaki yapıya göre ayırın.

```text
data/
  train/<sınıf_adı>/*.jpg
  val/<sınıf_adı>/*.jpg
  test/<sınıf_adı>/*.jpg
  field/<sınıf_adı>/*.jpg   # İsteğe bağlı bağımsız saha değerlendirmesi
```

Her bölümde tablodaki dört klasör adını kullanın. Veri sızıntısını azaltmak için aynı yaprağa veya çekim oturumuna ait fotoğrafları aynı bölümde tutun.

```sh
python -m pip install -r requirements.txt
python grape_leaf.py train --data data --checkpoint artifacts/model.pt
python grape_leaf.py evaluate --split data/test --checkpoint artifacts/model.pt
python grape_leaf.py evaluate --split data/field --checkpoint artifacts/model.pt
python grape_leaf.py predict --image leaf.jpg --checkpoint artifacts/model.pt
```

Eğitim ImageNet ağırlıklarıyla başlar. Önce sınıflandırma katmanı eğitilir, ardından tüm ağ daha düşük öğrenme hızıyla ince ayardan geçirilir. Model kaydı doğrulama makro F1 skoruna göre seçilir. Değerlendirme komutu doğruluğu, makro F1 skorunu ve sınıf bazında sonuçları verir.

## Veri ve model dosyaları

Özgün veri setine ve eğitilmiş model ağırlıklarına ulaşılamadı. Arşiv kayıtlarındaki model dosyasının adı `baseline_4class_f1_9047.pt`. Eğitim komutu, kullanılan veri seti ve veri ayrımına bağlı olarak yeni bir model dosyası üretir.
