import pandas as pd
import numpy as np

input_file = "raw_hand_data.csv"
output_file = "processed_hand_data.csv"

df = pd.read_csv(input_file)

processed_rows = []

for _, row in df.iterrows():

    coords = row[:-1].values.reshape(21,2)
    label = row["label"]

    # ======================
    # WRIST NORMALIZATION
    # ======================
    wrist = coords[0]
    coords = coords - wrist

    # ======================
    # SCALE NORMALIZATION
    # ======================
    middle_tip = coords[12]

    scale = np.sqrt(
        middle_tip[0]**2 + middle_tip[1]**2
    )

    if scale != 0:
        coords = coords / scale

    coords_flat = coords.flatten()

    # ======================
    # DISTANCE FEATURES
    # ======================
    fingertip_ids = [4,8,12,16,20]

    distances = []

    for tip in fingertip_ids:
        dist = np.sqrt(
            coords[tip][0]**2 +
            coords[tip][1]**2
        )
        distances.append(dist)

    final_data = list(coords_flat) + distances + [label]

    processed_rows.append(final_data)

# HEADER
header = []

for i in range(21):
    header.append(f"x{i}")
    header.append(f"y{i}")

header += ["d_thumb","d_index","d_middle","d_ring","d_pinky"]
header.append("label")

processed_df = pd.DataFrame(processed_rows, columns=header)

processed_df.to_csv(output_file, index=False)

print("Đã tạo file:", output_file)