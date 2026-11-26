# PERMANENT WORKFLOW RULE: STRICT BATCH-ONLY DEPLOYMENT (NO AUTO-PUSH / NO AUTO-DEPLOY)

1. **STRICTLY FORBIDDEN AFTER INDIVIDUAL PROMPTS:**
   - **NEVER** run `git push`, `railway up`, `fly deploy`, or `vercel --prod` automatically after completing a task or prompt.
   - Apply and verify ALL changes **100% locally** (`npm run build`, `tsc --noEmit`, Python `pytest` / checks, optional local `git add` + `git commit` ONLY without pushing).

2. **BATCH SEQUENTIAL COMMANDS LOCALLY:**
   - Execute sequential prompts cleanly in the local workspace and verify zero build/runtime errors locally.
   - End every completed prompt with this exact 1-line Turkish status:
     `✅ Yerel olarak tamamlandı (henüz sunucuya yüklenmedi). Sıradaki komutu bekliyorum — hepsi bitince tek seferde yayınlamak için "YÜKLE" yazın.`

3. **SINGLE-SHOT DEPLOY TRIGGER:**
   - Push to GitHub / deploy to Railway (or Fly.io + Vercel) **ONLY** when the user explicitly writes **`"YÜKLE"`**, **`"DEPLOY ET"`**, or **`"CANLIYA AL"`**.
   - When triggered, run one final full build/test check and push/deploy all accumulated changes in **one single batch**.
