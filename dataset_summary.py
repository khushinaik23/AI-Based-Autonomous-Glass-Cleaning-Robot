import os

dataset_path = "dataset"

folders = ["train", "valid", "test"]
classes = ["clean", "dirty"]

print("========== DATASET SUMMARY ==========")

for folder in folders:
    print(f"\n{folder.upper()} DATASET")

    for category in classes:
        path = os.path.join(dataset_path, folder, category)

        if os.path.exists(path):
            count = len([
                file for file in os.listdir(path)
                if file.lower().endswith((".jpg", ".jpeg", ".png"))
            ])

            print(category.capitalize(), "Images:", count)
        else:
            print("Folder not found:", path)

print("\nDataset analysis completed!")