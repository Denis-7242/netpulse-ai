# Git workflow (keep it simple)

1. **One person (Edna or Nancy) creates the repo** on GitHub: `netpulse-ai`, private. Add the other three as collaborators (Settings > Collaborators).
2. Everyone: `git clone <url>` then follow README Quick start.
3. `main` always works. Never push broken code to it.
4. Work on a branch named `yourname/topic`, e.g. `lewis/xgboost-baseline`:
   ```
   git checkout -b lewis/xgboost-baseline
   git add . && git commit -m "Add XGBoost baseline"
   git push -u origin lewis/xgboost-baseline
   ```
5. Open a Pull Request on GitHub and ask one teammate to look at it. Merge. Then `git pull` on main.
6. Pull from main every day before you start.
7. Notebooks: prefix with number and name (`02_lewis_rf_baseline.ipynb`). Clear outputs before committing if they're huge.
8. Never commit data files, models, passwords or API keys (`.gitignore` already blocks data/models).
