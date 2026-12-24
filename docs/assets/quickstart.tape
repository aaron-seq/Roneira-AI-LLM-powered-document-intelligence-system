# Terminal recording for README.md, made with https://github.com/charmbracelet/vhs
# Start the API first, activate .venv, then run this in the repository root:
#   vhs docs/assets/quickstart.tape
Output docs/assets/quickstart.gif

Require curl
Require python

Set Shell bash
Set Width 1000
Set Height 560
Set FontSize 17
Set Padding 20
Set Framerate 12
Set TypingSpeed 40ms

Type "curl http://localhost:8000/api/health/ready"
Enter
Sleep 1500ms
Enter
Type "python scripts/load_samples.py --pattern 'INV-*.pdf'"
Enter
# Long enough for ten invoices; a slow machine may need more.
Sleep 14s
