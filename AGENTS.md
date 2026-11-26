# QUANTUM EDGE — PERMANENT WORKFLOW RULE: STRICT BATCH-ONLY DEPLOYMENT

1. **STRICTLY FORBIDDEN AFTER INDIVIDUAL PROMPTS:**
   - **NEVER** run `git push`, `railway up`, `fly deploy`, or `vercel --prod` automatically after completing a task or prompt.
   - Even when a prompt asks for fixes, features, or tests, apply and verify ALL changes **100% locally** (`npm run build`, `tsc --noEmit`, Python `pytest` / checks, optional local `git add` + `git commit` ONLY without pushing).

2. **BATCH SEQUENTIAL COMMANDS LOCALLY:**
   - Execute each sequential prompt cleanly in the local workspace, verify zero build/runtime errors locally, and optionally create clean local git commits (`git add` + `git commit`) **WITHOUT pushing**.
   - At the end of each completed prompt, always end with this exact 1-line Turkish status:
     `✅ Yerel olarak tamamlandı (henüz sunucuya yüklenmedi). Sıradaki komutu bekliyorum — hepsi bitince tek seferde yayınlamak için "YÜKLE" yazın.`

3. **SINGLE-SHOT DEPLOY TRIGGER:**
   - Push to GitHub / deploy to Railway (or Fly.io + Vercel) **ONLY** when the user explicitly writes **`"YÜKLE"`**, **`"DEPLOY ET"`**, or **`"CANLIYA AL"`**.
   - When triggered, run one final full build/test check and push/deploy all accumulated changes in **one single batch**.
