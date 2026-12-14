from pathlib import Path
import pandas as pd
import re
import unicodedata

ROOT = Path.cwd()
SOURCE = ROOT / "data/intermediate/market_locations/maharashtra_market_coordinates.csv"
OUTPUT = ROOT / "data/intermediate/market_locations/maharashtra_market_coordinates_reviewed.csv"

df = pd.read_csv(SOURCE, low_memory=False)

def norm(value):
    value = str(value).lower().strip()
    value = unicodedata.normalize("NFKD", value)
    value = re.sub(r"\bapmc\b", " ", value)
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return " ".join(value.split())

def district_norm(value):
    value = norm(value)
    if value in ("ahmednagar", "ahilyanagar"):
        return "ahilyanagar"
    return value

df["district_key"] = df["district"].apply(district_norm)
df["market_key"] = df["market"].apply(norm)

# Strictly validate existing geocoder matches.
valid_seed = (
    (df["status"] == "MATCHED")
    & df["latitude"].notna()
    & df["longitude"].notna()
    & df["geocoded_name"].fillna("").str.contains(
        "Maharashtra", case=False
    )
)

def district_in_result(row):
    result = norm(row["geocoded_name"])
    district = row["district_key"]

    if district == "ahilyanagar":
        return "ahmednagar" in result or "ahilyanagar" in result

    return district in result

df["district_verified"] = df.apply(
    district_in_result, axis=1
)

df["review_status"] = "UNMATCHED"

df.loc[
    valid_seed & df["district_verified"],
    "review_status"
] = "VERIFIED_GEOCODER_MATCH"

df.loc[
    valid_seed & ~df["district_verified"],
    "review_status"
] = "DISTRICT_MISMATCH_REVIEW"

# Build a coordinate lookup only from district-verified matches.
seeds = df[df["review_status"] == "VERIFIED_GEOCODER_MATCH"]

lookup = (
    seeds.drop_duplicates(["district_key", "market_key"])
    .set_index(["district_key", "market_key"])
)

recovered = 0

for idx, row in df[df["review_status"] == "UNMATCHED"].iterrows():
    key = (row["district_key"], row["market_key"])

    if key in lookup.index:
        source = lookup.loc[key]

        df.loc[idx, "latitude"] = source["latitude"]
        df.loc[idx, "longitude"] = source["longitude"]
        df.loc[idx, "geocoded_name"] = source["geocoded_name"]
        df.loc[idx, "review_status"] = "RECOVERED_EXACT_NAME_VARIANT"
        recovered += 1

df.drop(columns=["district_key", "market_key", "district_verified"]).to_csv(
    OUTPUT, index=False
)

print("ORIGINAL LOCATIONS:", len(df))
print("RECOVERED NAME VARIANTS:", recovered)
print("\nREVIEW STATUS:")
print(df["review_status"].value_counts().to_string())
print("\nDISTRICT MISMATCHES:")
print(
    df[df["review_status"] == "DISTRICT_MISMATCH_REVIEW"][
        ["district", "market", "geocoded_name"]
    ].head(20).to_string(index=False)
)
print("\nOUTPUT:", OUTPUT)
