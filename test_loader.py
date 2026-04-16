from dataset_loader import ForestDataset

dataset = ForestDataset("../dataset/images", "../dataset/labels")

print("Dataset size:", len(dataset))

img, lbl = dataset[0]

print("Image shape:", img.shape)
print("Label shape:", lbl.shape)