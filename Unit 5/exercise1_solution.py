import os
import matplotlib.pyplot as plt
import numpy as np
import PIL
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from timm import create_model

# Ensure required packages are installed
try:
    import timm
except ImportError:
    os.system("pip install timm")

# Prepare Model and Data
model_name = "vit_base_patch16_224"
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print("Device =", device)

# Create a Vision Transformer model
model = create_model(model_name, pretrained=True).to(device)
model.eval()

# Define transforms for preprocessing
IMG_SIZE = (224, 224)
NORMALIZE_MEAN = (0.5, 0.5, 0.5)
NORMALIZE_STD = (0.5, 0.5, 0.5)
transforms = T.Compose([
    T.Resize(IMG_SIZE),
    T.ToTensor(),
    T.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
])

# Load ImageNet labels from a local file
label_file = '/home/user/ros2_ws/src/visual_nav/visual_nav/ilsvrc2012_wordnet_lemmas.txt'
if not os.path.exists(label_file):
    raise FileNotFoundError(f"{label_file} not found in the current directory.")
imagenet_labels = dict(enumerate(open(label_file).read().splitlines()))

# Load and preprocess the image
img = PIL.Image.open('/home/user/ros2_ws/src/visual_nav/visual_nav/goldfish.jpg')

# Ensure the image is RGB
if img.mode != 'RGB':
    img = img.convert('RGB')

# Apply the transforms
img_tensor = transforms(img).unsqueeze(0).to(device)

# Simple Inference
output = model(img_tensor)
print("Inference Result:")
print(imagenet_labels[int(torch.argmax(output))])

# Visualize the input image
plt.imshow(img)
plt.title("Input Image")
plt.axis('off')
plt.show()

# Extract patch embeddings
patches = model.patch_embed(img_tensor)
print("Image tensor shape:", img_tensor.shape)  
print("Patch embeddings shape:", patches.shape) 

# Visualization of Patches from the raw image
fig = plt.figure(figsize=(8, 8))
fig.suptitle("Visualization of Patches", fontsize=16)
img_array = np.array(img)  # Convert PIL image to NumPy array

for i in range(0, 196):  # Iterate over all patches
    x = i % 14
    y = i // 14
    # Slice the patch from the image array
    patch = img_array[y*16:(y+1)*16, x*16:(x+1)*16, :]
    ax = fig.add_subplot(14, 14, i + 1)
    ax.axis('off')  # Hide axes
    ax.imshow(patch)
plt.show()

# Visualize Position Embeddings
pos_embed = model.pos_embed
print("Position embeddings shape:", pos_embed.shape)  

cos = torch.nn.CosineSimilarity(dim=1, eps=1e-6)
fig = plt.figure(figsize=(8, 8))
fig.suptitle("Visualization of position embedding similarities", fontsize=24)
for i in range(1, pos_embed.shape[1]):
    sim = F.cosine_similarity(pos_embed[0, i:i+1], pos_embed[0, 1:], dim=1)
    sim = sim.reshape((14, 14)).detach().cpu().numpy()
    ax = fig.add_subplot(14, 14, i)
    ax.axes.get_xaxis().set_visible(False)
    ax.axes.get_yaxis().set_visible(False)
    ax.imshow(sim)
plt.show()

# Transformer Input
transformer_input = torch.cat((model.cls_token, patches), dim=1) + pos_embed
print("Transformer input: ", transformer_input.shape)

# Transformer Encoder and Output
print("Input tensor to Transformer (z0): ", transformer_input.shape)
x = transformer_input.clone()
for i, blk in enumerate(model.blocks):
    print("Entering the Transformer Encoder {}".format(i))
    x = blk(x)
x = model.norm(x)
transformer_output = x[:, 0]
print("Output vector from Transformer (z12-0):", transformer_output.shape)

# Transformer Multi-head Attention
print("Transformer Multi-head Attention block:")
attention = model.blocks[0].attn
print(attention)

# FC Layer Expansion
transformer_input_expanded = attention.qkv(transformer_input)[0]
print("Expanded to: ", transformer_input_expanded.shape)

# Split QKV
qkv = transformer_input_expanded.reshape(197, 3, 12, 64)  # (N=197, (qkv), H=12, D/H=64)
q = qkv[:, 0].permute(1, 0, 2)  # (H=12, N=197, D/H=64)
k = qkv[:, 1].permute(1, 0, 2)  # (H=12, N=197, D/H=64)
kT = k.permute(0, 2, 1)  # (H=12, D/H=64, N=197)

# Attention Matrix
attention_matrix = q @ kT
plt.imshow(attention_matrix[3].detach().cpu().numpy())

# Visualize Attention Matrix
fig = plt.figure(figsize=(16, 8))
fig.suptitle("Visualization of Attention", fontsize=24)

# Plot original image
ax = fig.add_subplot(2, 4, 1)
ax.imshow(img_array)
ax.axis('off')

# Visualize attention heatmaps
NO_ATTENTION_MAPS = 12            #Change the number of heatmaps that you need to visualise i.e 12
# Visualize attention heatmaps
for i in range(NO_ATTENTION_MAPS):
    attn_heatmap = attention_matrix[i, 100, 1:].reshape((14, 14)).detach().cpu().numpy()
    ax = fig.add_subplot(3, 4, i + 1)
    ax.imshow(attn_heatmap)
    ax.axis('off')
plt.show()

# Classification Head
result = model.head(transformer_output)
result_label_id = int(torch.argmax(result))

# Print the inference result
print("Inference result: id = {}, label name = {}".format(
    result_label_id, imagenet_labels[result_label_id]))