Dev log:

CHANGES TO IMPLEMENTATION (09-04-2026):
==========================

Added:
- TARGET_FPS constant (60)
- TARGET_FRAME_TIME constant (1000.0 / TARGET_FPS)
- CAMERA_SPEED constant (50.0 units/second)
- frameStartTime variable to track frame start
- keyW, keyS boolean flags for key state tracking
- Frame rate limiting with SDL_Delay() after GPU submission
- dtSeconds variable (dt converted from ms to seconds)
- KEY_UP event handler for releasing key flags
- Camera update logic using delta time scaling

Removed:
- Per-event camera movement in KEY_DOWN handler
- Fixed 1.0f movement amount

Modified:
- KEY_DOWN handler now sets key flags instead of moving camera
- Camera position update moved after event handling loop