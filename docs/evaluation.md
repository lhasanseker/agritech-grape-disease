# Değerlendirme notları

Temmuz 2026 kayıtlarında, dört sınıflı EfficientNet-B0 temel modeli için ayrılmış 638 test görüntüsünde doğruluk %90,5956 ve makro F1 0,9046808382 olarak raporlanmıştır. En iyi doğrulama makro F1 skoru 0,8955082286, seçilen tahmin güven eşiği ise 0,50'dir.

Ayrı saha değerlendirmelerinde 0,3814 ve 0,3455 makro F1 skorları kaydedildi. Bu değerler, kendi değerlendirme ayarlarıyla yürütülen arşivlenmiş çalışmalardan geliyor. Test ve saha sonuçları arasındaki fark, test skorunun gerçek çekim koşullarındaki performansı tahmin etmede sınırlı kaldığını gösteriyor.

Depodaki komutlar iki aşamalı aktarım öğrenmesi akışını yeniden kurar. Değerlendirme komutu her görüntü için en yüksek puanlı sınıfı kullanır. Arşiv skorlarını yeniden üretmek için özgün görüntüler, veri ayrımları, kaydedilmiş model ağırlıkları ve değerlendirme ayarları gerekir.
