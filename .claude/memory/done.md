# EVARIS Mode Fixes - DONE

All tasks completed:

1. ✓ Context size fixed: 8192 → 16384 in offline_bridge.py
2. ✓ Auto-fallback disabled in main.py
3. ✓ Modes button added to SETUP drawer in window.py
4. ✓ ModesPanel created with ONLINE/OFFLINE cards in providers_panel.py
5. ✓ All changes synced to local PC at E:\EVARIS\EVARIS\
6. ✓ Config reset to mode="gemini" (already was)

Final state:
- Model never auto-switches based on network
- Always starts Online (Gemini) at launch
- User controls mode via new Modes button in SETUP drawer
- No more "falling back to local when internet available" bug

All user requests fulfilled.