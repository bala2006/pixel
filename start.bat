@echo off
setlocal EnableExtensions
title Pixel 1.0 - chat with the trained model

rem ===========================================================================
rem  Pixel 1.0  --  double-click this file to chat with the trained model
rem ===========================================================================
rem
rem  WHAT THIS IS
rem    A ~10M-parameter language model trained from scratch on TinyStories
rem    (GPT-4 generated children's stories). It CONTINUES text. It does not
rem    answer questions and does not follow instructions -- there is no
rem    instruction tuning, and no reasoning training.
rem
rem  SAMPLE PROMPTS  (type one, then press Enter)
rem    Once upon a time
rem    The little girl was
rem    Tom and his friend went to the
rem    One day, a small dog
rem    Sara found a shiny stone
rem
rem  EXPECTED OUTPUT  (sampling varies, so wording differs each run)
rem    you> Once upon a time
rem    pixel> Once upon a time a little girl named Lucy was playing in the
rem           park. She was having so much fun that she did not want to go home.
rem
rem    you> Tom and his friend went to the
rem    pixel> Tom and his friend went to the theater. They were happy to play
rem           on the swings and slides. At the end of the day they were tired
rem           but happy.
rem
rem    you> One day, a small dog
rem    pixel> One day, a small dog was looking at a shiny dot in the grass.
rem           The small dog said, "I love your shiny flavour too!"
rem
rem  WHAT IT WILL NOT DO
rem    "What is 2 + 2?"        -> it continues the text, it does not answer
rem    "Write me some code"    -> it continues the text, it does not comply
rem    "Explain gravity"       -> it continues the text, it does not explain
rem    This is expected. It is a story model, not an assistant.
rem
rem  QUALITY
rem    Validation loss 1.79 / perplexity 5.97 after ~10 minutes of training on
rem    an RTX 4050. Grammar is mostly correct; expect occasional odd phrases
rem    and some repetition. It is a 10M-parameter research prototype.
rem
rem  COMMANDS
rem    exit   or   quit        leave
rem    Ctrl+C                  leave
rem
rem  SETTINGS  (edit the flags on the last line to experiment)
rem    --temperature 0.8       higher = more random;  0 = greedy and repetitive
rem    --top-p 0.95            nucleus sampling
rem    --top-k 40              keep the 40 most likely tokens
rem    --repetition-penalty 1.1  discourages repeating itself
rem    --max-new-tokens 80     how long the continuation is
rem    --seed 3                fix this for reproducible output
rem ===========================================================================

cd /d "%~dp0"

set "PYTHON=C:\Users\balac\.workbuddy-ai\binaries\python\envs\pixel-cuda\Scripts\python.exe"
set "PYTHONPATH=%~dp0src"
set "CONFIG=%~dp0configs\dense_10m.toml"
set "CHECKPOINT=%~dp0runs\PX-000-seed42-r02-packed\best.pt"

if not exist "%PYTHON%" (
    echo.
    echo [ERROR] Python environment not found at:
    echo         %PYTHON%
    echo.
    echo Create it with:
    echo   python -m venv C:\Users\balac\.workbuddy-ai\binaries\python\envs\pixel-cuda
    echo   ...then: pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
    echo   ...then: pip install numpy pytest
    echo.
    pause
    exit /b 1
)

if not exist "%CHECKPOINT%" (
    echo.
    echo [ERROR] No trained checkpoint found at:
    echo         %CHECKPOINT%
    echo.
    echo Train one first:
    echo   python scripts\prepare.py --out-dir data\v1 --vocab-size 8192 --input data\raw\TinyStoriesV2-GPT4-train.txt --valid-input data\raw\TinyStoriesV2-GPT4-valid.txt
    echo   python -m pixel.train --config configs\dense_10m.toml
    echo.
    pause
    exit /b 1
)

echo ===========================================================================
echo   Pixel 1.0  -  ~10M parameters, trained on TinyStories
echo ===========================================================================
echo.
echo   Type a STORY OPENING and press Enter. It continues your text.
echo   It does not answer questions - it is not an assistant.
echo.
echo   Try one of these:
echo     Once upon a time
echo     The little girl was
echo     Tom and his friend went to the
echo     One day, a small dog
echo     Sara found a shiny stone
echo.
echo   Type 'exit' to quit.
echo ===========================================================================
echo.

"%PYTHON%" -m pixel.generate --config "%CONFIG%" --checkpoint "%CHECKPOINT%" --chat --temperature 0.8 --top-p 0.95 --top-k 40 --repetition-penalty 1.1 --max-new-tokens 80 --seed 3

echo.
echo Session ended.
pause
