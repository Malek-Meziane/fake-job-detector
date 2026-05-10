import pandas as pd
import os

def load_real_jobs(path: str = "data/raw/linkedin_jobs.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    df["label"] = 1
    df["source"] = "linkedin"
    print(f"Real jobs loaded: {len(df)}")
    return df

def load_fake_jobs(path: str = "data/raw/fake_job_postings.csv") -> pd.DataFrame:
    df = pd.read_csv(path)

    # EMSCAD uses 'fraudulent' column: 1=fake, 0=real
    # Keep only the fake ones
    df = df[df["fraudulent"] == 1].copy()

    # Rename columns to match our real jobs structure
    df = df.rename(columns={
        "title": "title",
        "company_profile": "company",
        "description": "description",
        "location": "location",
        "employment_type": "job_type"
    })

    # Keep only relevant columns
    keep = ["title", "company", "location",
            "description", "job_type", "department",
            "requirements", "benefits"]
    available = [c for c in keep if c in df.columns]
    df = df[available]

    # Combine description + requirements into one text field
    df["description"] = df["description"].fillna("") + " " + \
                        df.get("requirements", pd.Series([""] * len(df))).fillna("")
    df["description"] = df["description"].str.strip()

    df = df.dropna(subset=["description"])
    df = df[df["description"].str.len() > 50]

    df["label"] = 0
    df["source"] = "emscad"

    print(f"Fake jobs loaded: {len(df)}")
    return df

def merge_datasets(real_df: pd.DataFrame,
                   fake_df: pd.DataFrame) -> pd.DataFrame:
    # Sample fake jobs to avoid massive imbalance
    n_real = len(real_df)
    n_fake = min(len(fake_df), n_real * 3)
    fake_sample = fake_df.sample(n=n_fake, random_state=42)

    df = pd.concat([real_df, fake_sample], ignore_index=True)
    df = df.drop_duplicates(subset=["description"])
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    os.makedirs("data/processed", exist_ok=True)
    df.to_csv("data/processed/combined_jobs.csv", index=False)

    print(f"\nCombined dataset:")
    print(f"Total jobs:  {len(df)}")
    print(f"Real jobs:   {(df['label']==1).sum()}")
    print(f"Fake jobs:   {(df['label']==0).sum()}")
    print(f"Saved to data/processed/combined_jobs.csv")

    return df