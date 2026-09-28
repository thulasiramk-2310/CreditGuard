"""Record a captioned walkthrough video of the demo UI (Playwright + ffmpeg).

Opens the live service, walks every tab with scripted clicks, and shows a
caption bar explaining each screen. Output: demo/creditguard_walkthrough.mp4
(1280x720). Requires `pip install playwright && playwright install chromium`
and ffmpeg on PATH.

Run:
    python scripts/record_demo.py
    python scripts/record_demo.py --url http://localhost:8000
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "demo"
LIVE = "https://creditguard-production-0556.up.railway.app"

CAPTION_JS = """
(text) => {
  let bar = document.getElementById('__caption');
  if (!bar) {
    bar = document.createElement('div');
    bar.id = '__caption';
    Object.assign(bar.style, {
      position: 'fixed', left: '50%', bottom: '24px', transform: 'translateX(-50%)',
      maxWidth: '1100px', width: 'calc(100% - 80px)', padding: '14px 22px',
      background: 'rgba(15,18,22,0.88)', color: '#fff', borderRadius: '12px',
      font: '600 20px/1.4 system-ui, Segoe UI, sans-serif', textAlign: 'center',
      zIndex: 99999, boxShadow: '0 6px 24px rgba(0,0,0,.35)',
    });
    document.body.appendChild(bar);
  }
  bar.style.display = text ? 'block' : 'none';
  bar.textContent = text;
}
"""


def say(page: Page, text: str, seconds: float) -> None:
    page.evaluate(CAPTION_JS, text)
    page.wait_for_timeout(int(seconds * 1000))


def scroll_to(page: Page, selector: str, seconds: float = 1.2) -> None:
    page.eval_on_selector(selector, "el => el.scrollIntoView({behavior: 'smooth', block: 'center'})")
    page.wait_for_timeout(int(seconds * 1000))


def top(page: Page) -> None:
    page.evaluate("window.scrollTo({top: 0, behavior: 'smooth'})")
    page.wait_for_timeout(800)


def tab(page: Page, name: str) -> None:
    top(page)
    page.click(f'button[data-tab="{name}"]')
    page.wait_for_timeout(900)


def walkthrough(page: Page, url: str) -> None:
    page.goto(url, wait_until="networkidle")
    page.wait_for_timeout(1500)
    say(page, "CreditGuard - an end-to-end MLOps system for loan-default risk, live on Railway.", 4.5)
    say(page, "One page served by the model API itself: scoring, model quality, drift, retraining and fairness.", 4.5)

    # --- Score -----------------------------------------------------------------
    say(page, "1 - Score an applicant: enter a few facts or pick an example profile (hand-made, not real people).", 4.5)
    page.click('button[data-p="Established, clean history"]')
    page.wait_for_selector(".result-prob", timeout=30000)
    page.wait_for_timeout(1200)
    say(page, "A 45-year-old with a clean repayment history: under 1% risk of default -> APPROVE.", 4.5)
    page.click('button[data-p="Over-stretched borrower"]')
    page.wait_for_timeout(2500)
    say(page, "An over-stretched borrower: large loan, heavy existing debt, recent rejection -> 32% risk -> DECLINE.", 5)
    say(page, "The bars explain WHY (SHAP): each factor that raised or lowered this applicant's risk.", 5)
    page.click('button[data-p="Recent late payments"]')
    page.wait_for_timeout(2500)
    say(page, "Recent late payments: 11% - just under the 12.1% decision threshold, so a borderline APPROVE.", 5)
    scroll_to(page, "#wiChart")
    page.select_option("#wiVar", "avg_days_late")
    page.wait_for_timeout(3000)
    say(page, "What-if: the live model re-scores this applicant as ONE input changes. Risk climbs with days late, then levels off.", 6)
    page.select_option("#wiVar", "existing_debt")
    page.wait_for_timeout(3000)
    say(page, "Same applicant, now varying existing debt - the dashed line is the APPROVE / DECLINE threshold.", 5)

    # --- How it works ------------------------------------------------------------
    tab(page, "pipeline")
    say(page, "2 - How it works: data -> features -> training -> validation -> deploy -> monitoring -> retraining.", 5)
    page.click("#playBtn")
    say(page, "Replay of the MLOps loop on REAL results: a 2019 model meets COVID-2020...", 4)
    scroll_to(page, "#loop", 1)
    say(page, "...drift is detected, a challenger is retrained, passes every gate and is promoted automatically.", 6)
    say(page, "2021-2026 are simulated scenario years: inflation drifts the inputs, but scores stay stable - no false retrain.", 7)
    page.wait_for_timeout(2000)

    # --- Model -----------------------------------------------------------------
    tab(page, "model")
    say(page, "3 - Model: LightGBM on 1.53M real loan decisions (2019-2020), tested on later months it never saw.", 5)
    say(page, "AUC 0.868 on unseen months. Overfitting gap only +0.017 (limit 0.05) - it generalises, it doesn't memorise.", 6)
    scroll_to(page, "#baseChart")
    say(page, "LightGBM beat logistic regression and XGBoost in cross-validation; AUC holds steady month by month.", 5)
    scroll_to(page, "#bizKpis")
    say(page, "Business impact on unseen months: 38% of expected credit loss avoided while still approving 96.7% of applicants.", 6)
    scroll_to(page, "#bizChart")
    say(page, "Versus approving everyone: loss avoided minus margin lost on declined good customers = 13.9M net benefit.", 6)

    # --- Data & drift --------------------------------------------------------------
    tab(page, "drift")
    say(page, "4 - Data & drift: default rates climb into early 2020, then COVID collapses volumes and lenders tighten.", 6)
    scroll_to(page, "#driftTable")
    say(page, "Evidently feature drift + PSI score drift catch it - both reports trigger retraining.", 5)
    scroll_to(page, "#live")
    say(page, "Live from this deployment's Prometheus metrics: throughput, latency, errors, memory and CPU - what Grafana plots.", 6)

    # --- Retraining ----------------------------------------------------------------
    tab(page, "retrain")
    say(page, "5 - Retraining: champion vs challenger scored on the same unseen COVID window.", 5)
    say(page, "Promotion needs every gate: drift detected, AUC gain >= 0.002, stability not worse, AUC above 0.70.", 6)

    # --- Simulation ------------------------------------------------------------------
    tab(page, "sim")
    say(page, "6 - 2021-2026 simulation: real 2020 applications with RBI-anchored inflation and stress. Simulation only.", 6)
    scroll_to(page, "#simTable")
    say(page, "Feature drift grows with inflation, scores stay stable - the trigger correctly stays quiet.", 5)

    # --- Fairness --------------------------------------------------------------------
    tab(page, "fair")
    say(page, "7 - Fairness: gender and language are never model inputs. Approval rates pass the four-fifths rule.", 6)
    say(page, "Honest finding: by age, recall differs - reported as a known limitation to monitor, not hidden.", 6)
    page.select_option("#fairSrc", "production_in_sample")
    page.wait_for_timeout(1500)

    top(page)
    page.click('button[data-tab="score"]')
    say(page, "Versioned with DVC + MLflow, trained + tested in CI (65 tests), deployed by GitHub Actions, monitored and self-retraining.", 6)
    say(page, "CreditGuard MLOps - thank you.", 3)
    say(page, "", 0.5)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default=LIVE)
    args = ap.parse_args()

    OUT_DIR.mkdir(exist_ok=True)
    raw = OUT_DIR / "raw"
    shutil.rmtree(raw, ignore_errors=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context(viewport={"width": 1280, "height": 720},
                                  record_video_dir=str(raw), record_video_size={"width": 1280, "height": 720})
        page = ctx.new_page()
        walkthrough(page, args.url)
        ctx.close()  # finalises the video file
        browser.close()
    webm = next(raw.glob("*.webm"))
    mp4 = OUT_DIR / "creditguard_walkthrough.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(webm),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-movflags", "+faststart", str(mp4)],
                   check=True)
    shutil.rmtree(raw, ignore_errors=True)
    print(f"wrote {mp4} ({mp4.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
