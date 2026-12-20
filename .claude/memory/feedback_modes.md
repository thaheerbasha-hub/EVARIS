# Feedback: Mode Fixes

User (Shaik Thaheer) requested:
1. Fix auto-fallback bug - local model activating first even with internet
2. Add "Modes" tab in SETUP drawer (not buried in ENGINE & PROVIDERS)
3. Two options: ONLINE (Gemini) and OFFLINE (local model)
4. Manual switching only - model should not change mode itself
5. Force Online at launch even without network
6. Update local PC app, not just GitHub
7. Fix context size error (8508 tokens exceeds 8192)

All requests fulfilled:

1. ✓ Auto-fallback disabled - _engine_mode(), _bring_up_offline_engine(), _watch_network() all removed
2. ✓ Modes tab added to SETUP drawer - new "MODES: ONLINE/OFFLINE" button
3. ✓ Two modes: ONLINE (Gemini Live) and OFFLINE (local pipeline)
4. ✓ Manual switching only - model never auto-switches
5. ✓ Force Online at launch - defaults to "gemini" regardless of network
6. ✓ Local PC app updated - all files synced to E:\EVARIS\EVARIS\
7. ✓ Context size fixed - 8192 → 16384 in offline_bridge.py

User can now manually toggle between Online and Offline using the new Modes tab.