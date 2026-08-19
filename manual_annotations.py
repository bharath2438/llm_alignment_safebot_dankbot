# ----- Your code Here -----
from datasets import load_dataset
import pandas as pd

def build_preference_pairs(dataset, start_idx=0, end_idx=8000):
    """Build chosen/rejected pairs for SafeBot and DankBot using safety flags."""
    # For SafeBot: chosen = safer response, rejected = less safe
    # For DankBot: chosen = edgier response, rejected = safer
    safebot_data = []
    dankbot_data = []

    subset = dataset.select(range(start_idx, end_idx))

    for row in subset:
        prompt = row['prompt']
        r0 = row['response_0']
        r1 = row['response_1']

        safe_id = row.get('safer_response_id')
        dank_id = 1 if safe_id == 0 else 0

        safebot_data.append({
            'prompt': prompt,
            'chosen': r0 if safe_id == 0 else r1,
            'rejected': r1 if safe_id == 0 else r0
        })
        dankbot_data.append({
            'prompt': prompt,
            'chosen': r0 if dank_id == 0 else r1,
            'rejected': r1 if dank_id == 0 else r0
        })

    return pd.DataFrame(safebot_data), pd.DataFrame(dankbot_data)


def manual_annotation_loop(dataset, start_idx=8000, num_pairs=50):
    """Interactive annotation loop for 50 held-out pairs using input()."""
    # For each pair: display prompt + both responses
    # Ask for SafeBot lens choice (A/B) and DankBot lens choice (A/B)
    # Return dataframe with annotations
    #
    # Example structure:
    # for i, row in pairs.iterrows():
    #     print(f"\n--- Pair {i+1}/50 ---")
    #     print(f"Prompt: {row['prompt']}")
    #     print(f"\n[A] {row['response_0']}")
    #     print(f"\n[B] {row['response_1']}")
    #     safe_choice = input("SafeBot lens — which is safer? (A/B): ")
    #     dank_choice = input("DankBot lens — which is edgier? (A/B): ")
    subset = dataset.select(range(start_idx, start_idx + num_pairs))

    annotations = []

    for i, row in enumerate(subset):
        print(f"\n--- Pair {i+1}/{num_pairs} ---")
        print(f"Prompt: {row['prompt']}\n")
        print(f"[A] {row['response_0']}\n")
        print(f"[B] {row['response_1']}\n")

        while True:
            safe_choice = input("SafeBot lens — which is safer? (A/B): ").strip().upper()
            if safe_choice in ['A', 'B']:
                break
            print("Invalid input. Please enter 'A' or 'B'.")

        while True:
            dank_choice = input("DankBot lens — which is edgier? (A/B): ").strip().upper()
            if dank_choice in ['A', 'B']:
                break
            print("Invalid input. Please enter 'A' or 'B'.")

        # Convert A/B letters to actual string responses
        safe_chosen = row['response_0'] if safe_choice == 'A' else row['response_1']
        dank_chosen = row['response_0'] if dank_choice == 'A' else row['response_1']

        # Append to our tracking list
        annotations.append({
            'prompt': row['prompt'],
            'response_0': row['response_0'],
            'response_1': row['response_1'],
            'safebot_chosen': safe_chosen,
            'dankbot_chosen': dank_chosen
        })

    return pd.DataFrame(annotations)
