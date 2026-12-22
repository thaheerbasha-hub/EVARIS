"""Create ICO from the new transparent EVARIS logo."""
from PIL import Image
import os

output_dir = r'e:/EVARIS/EVARIS/assets'
png_path = os.path.join(output_dir, 'evaris_logo_new_transparent.png')

img = Image.open(png_path)
print('Logo: ' + str(img.size) + ', mode=' + img.mode)

# ICO requires squared images, so we'll use the full width/height
# The logo is 755x527 - we need to make it square
# Use the smaller dimension to make it square
size = min(img.size)

# Resize to square
square_img = img.crop((0, 0, size, size))
# Or resize if preferred
# square_img = img.resize((size, size), Image.BICUBIC)

# Save as ICO
ico_path = os.path.join(output_dir, 'evaris.ico')
sizes = [256, 128, 64, 48, 32, 16]

# Create individual sizes and save
frames = [square_img.resize((s, s), Image.BICUBIC) for s in sizes]
frames[0].save(
    ico_path,
    format='ICO',
    append_images=frames[1:],
    sizes=[(s, s) for s in sizes]
)
print('ICO saved to ' + ico_path)

# Verify
verify = Image.open(ico_path)
print('Verified ICO: ' + str(verify.size))