# NSE Swing Terminal (GitHub Pages + NSE UDiFF Bhavcopy)

Free, mobile-friendly evening swing scanner for NSE stocks & fresh Day-3+ IPO inside bars.

## 5-Minute Setup
1. Push all files in this folder to a GitHub repository (e.g. `nse-swing-terminal`).
2. Go to **Settings -> Pages -> Branch: `main` (`/root`) -> Save**.
3. Go to **Settings -> Actions -> General -> Workflow permissions -> Read and write permissions -> Save**.
4. Edit `watchlist.txt` with your <= 100 NSE symbols (can be edited anytime from the GitHub mobile app).
5. Open **Actions -> Daily NSE Swing Scan (Bhavcopy) -> Run workflow** for your first scan, then bookmark `https://<your-username>.github.io/<repo-name>/` on your phone.

## Data Source Note
- Uses **official NSE UDiFF Bhavcopy** (`--source auto`) so newly listed IPOs appear on Day 1 with exact NSE volumes, automatically falling back to `yfinance` if NSE throttles a cloud IP.
- Raw NSE Bhavcopy prices are unadjusted for historical stock splits or bonus issues; verify recent corporate actions on FYERS charts before placing orders.
