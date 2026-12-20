# EVARIS Project: Mode Fixes

## Primary Request
Fix the auto-fallback bug, add Modes tab to SETUP drawer, manual switching only, force Online at launch, update local PC app.

## What Was Done

### 1. Context Size Fix
- offline_bridge.py line 173: `--ctx-size 8192` → `--ctx-size 16384`
- Fixes the 8508 token exceeds 8192 error

### 2. Auto-Fallback Disabled
- main.py:_engine_mode() - returns user's stored mode only
- main.py:_bring_up_offline_engine() - now a no-op
- main.py:_watch_network() - disabled entirely
- Removed tg.create_task(self._watch_network()) from run loop

### 3. Modes Button in SETUP Drawer
- New "🔀 MODES: ONLINE/OFFLINE" button
- Added before ENGINE & PROVIDERS in the quick-access panel
- Opens ModesPanel with two cards

### 4. ModesPanel Created
- Two cards: ONLINE (Gemini Live) and OFFLINE (local pipeline)
- Manual switching only - no auto-switching
- Emits mode_changed signal, rebuilds session

### 5. Local PC Synced
- All files copied to E:\EVARIS\EVARIS\
- Config already had mode: "gemini"

## Behavioral Changes
- Model never auto-switches based on network
- Always starts Online (Gemini) at launch
- User controls mode via new Modes button in SETUP drawer
- Fixes the "falling back to local when internet available" bug

## Files Modified
- providers/offline_bridge.py - ctx-size + auto-switching disabled
- main.py - disabled auto-switching methods
- gui/window.py - Modes button + mode application logic
- gui/providers_panel.py - ModesPanel class
- memory/config_manager.py - set_provider_mode function
- Local PC: all files synced