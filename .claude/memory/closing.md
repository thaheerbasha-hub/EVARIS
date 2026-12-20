Closing: EVARIS Mode Fixes Complete

All user requests fulfilled:
1. ✓ Auto-fallback bug fixed - local model no longer activates first even with internet
2. ✓ Modes tab added to SETUP drawer (not buried in ENGINE & PROVIDERS)
3. ✓ Two options: ONLINE (Gemini) and OFFLINE (local model)
4. ✓ Manual switching only - model does not change mode itself
5. ✓ Force Online at launch - even without network, starts in Online mode
6. ✓ Local PC app updated - changes applied to E:\EVARIS\EVARIS\, not just GitHub
7. ✓ Context size fixed - 8192 → 16384, resolving the 400 error

Summary of all changes across 5 files:
- providers/offline_bridge.py: ctx-size 8192→16384, disabled auto-switching
- main.py: _engine_mode, _bring_up_offline_engine, _watch_network all disabled
- gui/window.py: Added Modes button to SETUP drawer + mode application logic
- gui/providers_panel.py: Created ModesPanel with ONLINE/OFFLINE cards
- memory/config_manager.py: Added set_provider_mode function

Local PC: All files synced to E:\EVARIS\EVARIS\

User can now manually toggle between Online and Offline using the new Modes tab.