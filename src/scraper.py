from jobspy import scrape_jobs
import pandas as pd
import os

def scrape_linkedin_jobs(search_term: str,
                          location: str,
                          results_wanted: int = 100) -> pd.DataFrame:

    print(f"Scraping {results_wanted} jobs for '{search_term}' in '{location}'...")

    jobs = scrape_jobs(
        site_name=["linkedin"],
        search_term=search_term,
        location=location,
        results_wanted=results_wanted,
        hours_old=720,
        linkedin_fetch_description=True
    )

    keep_cols = [
        "title", "company", "location", "description",
        "job_type", "min_amount", "max_amount", "date_posted"
    ]
    available = [c for c in keep_cols if c in jobs.columns]
    jobs = jobs[available]

    jobs = jobs.dropna(subset=["description"])
    jobs = jobs.drop_duplicates(subset=["description"])

    jobs["label"] = 1

    os.makedirs("data/raw", exist_ok=True)
    output_path = "data/raw/linkedin_jobs.csv"
    if os.path.exists(output_path):
        existing = pd.read_csv(output_path)
        jobs = pd.concat([existing, jobs], ignore_index=True)
        jobs = jobs.drop_duplicates(subset=["description"])

    jobs.to_csv(output_path, index=False)
    print(f"Total real jobs in dataset: {len(jobs)}")

    print(f"Scraped {len(jobs)} real jobs")
    print(f"Saved to data/raw/linkedin_jobs.csv")

    return jobs