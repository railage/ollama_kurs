@echo off
echo Starting RagChat local server...
start "RagChat Server" cmd /k "cd /d D:\ollama_new\ollama && python rag_chat.py"
ping -n 4 127.0.0.1 >nul
echo Connecting SSH tunnel to http://94.156.179.57 ...
echo Keep this window open while presenting!
ssh -N -R 0.0.0.0:80:127.0.0.1:5000 root@94.156.179.57
pause
