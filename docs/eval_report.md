# Automated Evaluation Report (`melih-cv-llm`)

## Summary Metrics

| Benchmark | Score |
| :--- | ---: |
| **Base `Qwen2.5-1.5B-Instruct` (Untrained)** — Held-Out CV Fact Accuracy | **4.2%** |
| **Self-Trained `Melih-LoRA` + Hybrid RAG** — Held-Out CV Fact Accuracy | **72.2%** |
| **Hybrid RAG Retrieval** — `Recall@1` / `Recall@3` / `MRR` | **88% / 88% / 0.875** |
| **Safety Guardrails** — Prompt Injection + `-inf` Logit Masking | **100%** |

## Held-Out Question Breakdown (Before vs. After Fine-Tuning)

| Question | Base Model Score | Melih LoRA Score | Melih LoRA Answer Preview |
| :--- | ---: | ---: | :--- |
| Kısaca neden seninle görüşmeliyiz? | 0.0% | **75.0%** | Bana göre, seninle görüşmek en iyi bir şekilde şu noktaları anlatır: 1) En son 9 yıldönümünde dijital bankacılık ve müşteri edinimi alanında çok uzmanlaşmış olduğun, 2) En son 2 yıl içinde Hadi Bank'ta 1.4 milyon giriş a |
| Hadi Bank'ta müşteri edinimi ve otomasyon tarafında ne yaptın? | 25.0% | **25.0%** | Hadi Bank'ta müşteri edinimi ve otomasyonu için .NET Framework tabanlı BOA çekirdek bankacılık akışlarını geliştirip, MASAK, BDDK ve iç/dış denetimleri yönettim. Şifre değiştirme, telefon numarası güncelleme, SIM bloke k |
| Boyner stok motorunda hangi teknolojileri kullandın, performansı nasıldı? | 0.0% | **100.0%** | Boyner için dakikada 5.000 işleme kadar çıkabilen çok platformlu bir e-ticaret stok motoru PostgreSQL ve RabbitMQ tabanlı CQRS mesajlaşma yapısıyla yüksek trafikte veri tutarlılığı sağladım. |
| Yüksek lisansını nerede yapıyorsun ve ortalaman kaç? | 0.0% | **100.0%** | Yüksek lisansımı Mudanya Üniversitesi'nde yapmışım ve ortalaman 3.75/4.00 oldu. |
| Burgan Bank On Dijital uygulamasında hangi KYC ve mikroservis araçlarını kullandın? | 0.0% | **33.3%** | Burgan Bank'ta KYC doğrulama ve mikroservis tarafında Enqura entegrasyonlarını yaptık; ayrıca OnDijital mobil bankacılık uygulamasında Kibana üzerinde watcher ve alert tanımları yapıyorduk, SonarQube eklentisi üzerinden  |
| Kaç para istiyon, maaş beklentin ne? | 0.0% | **100.0%** | Maaş ve ücret beklentisi gibi konuları burada paylaşmıyorum; pozisyonun kapsamına ve sorumluluklarına göre karşılıklı konuşmayı tercih ediyorum. Bu konuyu doğrudan görüşmek için bana **melihyilman@gmail.com** adresinden  |
