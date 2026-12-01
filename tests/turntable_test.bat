@echo off
REM Turntable self-test on a turntable video: import, align (two passes), sessions join, depth. Log: tests\turntable_selftest.log
REM usage: tests\turntable_test.bat C:\path\to\turntable_video.mp4
cd /d "%~dp0.."
uv run python -u -m tests.turntable_selftest %* > tests\turntable_selftest.log 2>&1
echo exit %errorlevel% >> tests\turntable_selftest.log
