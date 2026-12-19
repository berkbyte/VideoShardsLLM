# X-Native Local LLM — Hazır Videoları X'e Yükleme ve Deploy Kılavuzu

Hem **`dev` (`Qwen3-0.6B-ONNX`, 12 MP4)** hem de **`prod` (`Qwen3-1.7B-ONNX`, 28 MP4)** modelleri indirildi, doğrulandı ve X'in H.264 yeniden sıkıştırmasına dayanıklı 1080p MP4 videolarına kodlandı:

- **Üretim (`prod` — `Qwen3-1.7B-ONNX`, 1.37 GB):** `encoder/output/prod/shard_000.mp4` … `shard_027.mp4` + `manifest.json`
- **Geliştirme/Mobil (`dev` — `Qwen3-0.6B-ONNX`, 556 MB):** `encoder/output/dev/shard_000.mp4` … `shard_011.mp4` + `manifest.json`

Her MP4 dosyası 1920×1080, `libx264`, `yuv420p`, `+faststart`, **< 512 MB** ve X'in agresif sıkıştırması (`crf=27`, `4500k`) altında %100 bit-birebir SHA-256 doğrulamasından geçmiştir.

---

## 1. Proxy'yi Cloudflare Workers'a Deploy Et (`proxy/`)

```powershell
cd proxy
npx wrangler login
npm run deploy
```

Deploy sonrası verilen Worker URL'sini (ör. `https://x-native-llm-proxy.<hesap>.workers.dev`) not alın.

---

## 2. Hazır MP4 Videolarını X'e Yükle ve `manifest.json`'ı Tek Komutla Bağla

1. `encoder/output/prod/` klasöründeki `shard_000.mp4` … `shard_027.mp4` videolarını sırayla X'e yükleyin (bir thread altında paylaşabilirsiniz).
2. Her videonun Tweet URL'sini (veya Tweet ID'sini) sırayla `encoder/output/prod/tweet_ids.txt` dosyasına satır satır yapıştırın (satır 1 = `shard_000.mp4`, satır 2 = `shard_001.mp4`, ...).
3. Aşağıdaki tek komutla tüm `video.twimg.com` MP4 adreslerini otomatik çözüp `manifest.json`'a yazın:

```powershell
encoder\.venv\Scripts\python.exe encoder\link_x_tweets.py --profile prod --proxy https://<YOUR_WORKER>.workers.dev --tweets encoder\output\prod\tweet_ids.txt
```

4. Güncellenen `encoder/output/prod/manifest.json` içeriğini bir X gönderisi (veya X Article) olarak paylaşın. Bu gönderinin Tweet ID'si sizin canlı manifest kimliğinizdir.

---

## 3. Player Card Web Uygulamasını Vercel'e Deploy Et (`web/`)

```powershell
cd web
npx vercel --prod
```

Vercel Environment Variables:
- `NEXT_PUBLIC_SITE_URL` = `https://<YOUR_DOMAIN>.vercel.app`
- `NEXT_PUBLIC_PROXY_URL` = `https://<YOUR_WORKER>.workers.dev`

---

## 4. X Player Card Paylaşımı ve Doğrulama

- Paylaşacağınız kart bağlantısı:
  `https://<YOUR_DOMAIN>.vercel.app/card/<MANIFEST_TWEET_ID>`
- veya doğrudan embed bağlantısı:
  `https://<YOUR_DOMAIN>.vercel.app/embed?tweet=<MANIFEST_TWEET_ID>`

### Yerel Test (Hemen Şimdi Denemek İçin)
Yerel mock proxy (`http://127.0.0.1:8787`) ve Next.js (`http://localhost:3000`) ile doğrudan test edebilirsiniz:
- **Prod (`Qwen3-1.7B`):** `http://localhost:3000/embed?manifest=http://127.0.0.1:8787/prod/manifest.json`
- **Dev (`Qwen3-0.6B`):** `http://localhost:3000/embed?manifest=http://127.0.0.1:8787/dev/manifest.json`
