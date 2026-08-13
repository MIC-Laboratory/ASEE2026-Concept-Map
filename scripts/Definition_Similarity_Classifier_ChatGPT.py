
import pandas as pd
import itertools
from openai import OpenAI
from pydantic import BaseModel, Field
from typing import Literal
from dotenv import load_dotenv
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import time

# Setup
load_dotenv()
client = OpenAI()
model = "o3-mini"

# Structured model
class TextClassification(BaseModel):
    label: Literal['Category 0', 'Category 1', 'Category 2', 'Category 3'] = Field(description="The label of the text.")
    reason: str = Field(description="Reason for labeling the text as such.")

# Load data
df = pd.read_excel("data/Human_Definition.xlsx")
pairs = list(itertools.combinations(df[['Term', 'Definition']].values.tolist(), 2))

# Threading config
MAX_WORKERS = 20
REQUEST_INTERVAL = 0.01  # throttle to ~100 req/sec

def classify_pair(pair):
    (term1, def1), (term2, def2) = pair
    prompt = f"""
Given two definitions, classify their pairwise similarity into one of the following categories:
Category 0 - No Semantic Overlap
The definitions describe entirely unrelated concepts, with no shared meaning, context, or domain.

Example:

Definition 1: "Bicycle - a human-powered vehicle with two wheels."

Definition 2: "Photosynthesis - the process by which plants convert sunlight into energy."
→ Category: 0

Category 1 - Related Domain, Distinct Concepts
The definitions are from the same general domain or context (e.g., science, economics, technology), but they refer to distinct concepts. There is thematic or contextual proximity, but little to no semantic overlap in their meanings.
 
Example:

Definition 1: "Weather - short-term atmospheric conditions like rain or sunshine."

Definition 2: "Climate - long-term patterns of temperature and weather in a region."
→ Category: 1

Category 2 - Partial Semantic Overlap
The definitions describe concepts that are closely related or partially overlapping in meaning. One might be a subtype, special case, or broader category of the other. The concepts are not identical but share key semantic elements.

Example:

Definition 1: "Tablet - a portable computing device with a touchscreen interface."

Definition 2: "iPad - a tablet device designed and manufactured by Apple."
→ Category: 2

Category 3 - Full Semantic Overlap
The definitions describe the same concept, expressed in different words. The meanings are equivalent or nearly identical, even if phrased differently.

Example:

Definition 1: "Dog - a domesticated animal known for loyalty and often kept as a pet."

Definition 2: "A domesticated canine, typically kept as a pet or for companionship."
→ Category: 3

Classification Task:
Given the following two definitions, classify their semantic similarity into Category 0, 1, 2, or 3.

Definition 1 ({term1}): {def1}
Definition 2 ({term2}): {def2}

→ Category: [0-3]
"""
    try:
        response = client.beta.chat.completions.parse(
            model=model,
            messages=[
                {"role": "developer", "content": "You are a Professional Neurodiversity researcher."},
                {"role": "user", "content": prompt}
            ],
            response_format=TextClassification,
            reasoning_effort="high",
        )
        label = response.choices[0].message.parsed.label
        reason = response.choices[0].message.parsed.reason
    except Exception as e:
        label = "Error"
        reason = str(e)

    time.sleep(REQUEST_INTERVAL)
    return {
        "Term 1": term1,
        "Term 2": term2,
        "Label": label,
        "Reason": reason
    }

# Main loop with tqdm update pattern
for i in range(10):
    output_file = f"ChatGPT_definition_similarity_classification_Trial{i}.csv"

    if os.path.exists(output_file):
        existing_df = pd.read_csv(output_file)
        existing_pairs = set(zip(existing_df['Term 1'], existing_df['Term 2']))
    else:
        existing_df = pd.DataFrame()
        existing_pairs = set()

    to_classify = [pair for pair in pairs
                   if (pair[0][0], pair[1][0]) not in existing_pairs and
                      (pair[1][0], pair[0][0]) not in existing_pairs]

    new_results = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(classify_pair, pair) for pair in to_classify]
        with tqdm(total=len(futures), desc=f"Trial {i}") as pbar:
            for future in as_completed(futures):
                result = future.result()
                new_results.append(result)
                pbar.update(1)

    if new_results:
        df_new = pd.DataFrame(new_results)
        final_df = pd.concat([existing_df, df_new], ignore_index=True)
        final_df.to_csv(output_file, index=False)
    else:
        print(f"No new pairs to classify for Trial {i}.")
