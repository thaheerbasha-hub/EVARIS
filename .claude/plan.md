# EVARIS Mode Fixes - Complete

## Summary of Changes

### 1. Fixed Context Size Bug
- **offline_bridge.py** line 173: `--ctx-size 8192` → `--ctx-size 16384`
- Fixes: "request (8508 tokens) exceeds the available context size (8192 tokens)"

### 2. Disabled Auto-Fallback
- **main.py** `_engine_mode()`: Returns user's stored mode only - defaults to "gemini" at launch
- **main.py** `_bring_up_offline_engine()`: Now a no-op
- **main.py** `_watch_network()`: Disabled - removed network monitoring
- **Removed** `tg.create_task(self._watch_network())` from run loop

### 3. Added Modes Button to SETUP Drawer
- **window.py**: New `🔀 MODES: ONLINE/OFFLINE` button before ENGINE & PROVIDERS
- **providers_panel.py**: New `ModesPanel` class with two mutually exclusive cards
  - ONLINE — GEMINI LIVE (value="gemini")
  - OFFLINE — MY OWN SETUP (value="pipeline")
- **window.py**: `_open_modes()` and `_on_modes_applied(mode)` methods

### 4. Local PC Synced
- All files copied from `E:\AI-Tools\EVARIS\` to `E:\EVARIS\EVARIS\`
- Local config already had `"mode": "gemini"`

## Key Behavioral Change
- Model **never auto-switches** based on network
- At launch: **Always starts in ONLINE (Gemini) mode**, even without network
- User has **full manual control** via new Modes button in SETUP drawer
- No more "falling back to local when internet available" bug

## Files Modified
- `providers/offline_bridge.py` - ctx-size fix
- `main.py` - disabled auto-switching
- `gui/window.py` - Modes button + mode application logic
- `gui/providers_panel.py` - ModesPanel class
- `memory/config_manager.py` - set_provider_mode function
- Local PC: all files synced to `E:\EVARIS\EVARIS\`

**Done.** The user can now manually toggle between Online and Offline using the new Modes tab. The model will never auto-switch - user has full control.