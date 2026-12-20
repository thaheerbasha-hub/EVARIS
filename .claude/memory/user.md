# User Profile: Shaik Thaheer

## Role
Developer of EVARIS, a cross-platform personal AI assistant

## Preferences
- Wants manual mode control - model should NOT change mode itself
- Online should be the normal/launch mode (Gemini)
- Offline should be the local model (pipeline/STT→LLM→TTS)
- Mode changes should be done manually via a SETUP drawer tab, not buried in ENGINE & PROVIDERS
- Local app at `E:\EVARIS\EVARIS\` must be updated, not just GitHub

## Key Issues Fixed
1. Auto-fallback bug: local model no longer auto-activates when internet is available
2. Context size: `--ctx-size` changed from 8192 to 16384
3. Modes tab added to SETUP drawer for manual Online/Offline switching
4. All changes synced to local PC, not just GitHub

## Files Modified (by this session)
- `providers/offline_bridge.py` - ctx-size fix + disabled auto-switching
- `main.py` - disabled _engine_mode auto-switching, _bring_up_offline_engine, _watch_network
- `gui/window.py` - added Modes button to SETUP drawer + _open_modes/_on_modes_applied
- `gui/providers_panel.py` - added ModesPanel class with ONLINE/OFFLINE cards
- `memory/config_manager.py` - added set_provider_mode function
- Local PC: all files synced to `E:\EVARIS\EVARIS\`