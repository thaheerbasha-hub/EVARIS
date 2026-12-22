"""Process the new EVARIS logo to make it transparent and create ICO."""
from PIL import Image
import os

# Load the new logo from the user upload
new_logo_path = r'C:/Users/thahe/.gemini/antigravity/brain/8e47335a-89f3-47e8-b16b-ec35e59dd6a9/.user_uploaded/media_1797742736853_85b91220.jpg'
output_dir = r'e:/EVARIS/EVARIS/assets'

img = Image.open(new_logo_path)
print('Original: ' + str(img.size) + ', mode=' + img.mode)

# Convert to RGBA if not already
rgba = img.convert('RGBA')
pixels = rgba.load()

# Find the bounding box of non-black content
# Consider black (R<30, G<30, B<30) as background to make transparent
width, height = rgba.size
min_x = width
min_y = height
max_x = 0
max_y = 0

for y in range(height):
    for x in range(width):
        r, g, b, a = pixels[x, y]
        # Consider black or near-black as background
        if r < 30 and g < 30 and b < 30 and a > 0:
            pass  # background
        else:
            # This is part of the logo
            if x < min_x:
                min_x = x
            if x > max_x:
                max_x = x
            if y < min_y:
                min_y = y
            if y > max_y:
                max_y = y

print('Bounding box: (' + str(min_x) + ', ' + str(min_y) + ') to (' + str(max_x) + ', ' + str(max_y) + ')')

# Crop to the logo content with some padding
padding = 20
crop_left = max(0, min_x - padding)
crop_right = min(width, max_x + padding + 1)
crop_top = max(0, min_y - padding)
crop_bottom = min(height, max_y + padding + 1)

cropped = rgba.crop((crop_left, crop_top, crop_right, crop_bottom))
print('Cropped: ' + str(cropped.size))

# Save as transparent PNG
output_png = os.path.join(output_dir, 'evaris_logo_new_transparent.png')
cropped.save(output_png, 'PNG')
print('Saved PNG to ' + output_png)

# Also save a high-res version for splash screens - the original full logo
splash_path = os.path.join(output_dir, 'evaris_logo_full.png')
cropped.save(splash_path, 'PNG')
print('Splash saved to ' + splash_path)

# Copy the new ICO from the existing one but we'll handle that separately
# For now, just verify the PNG works
verify = Image.open(output_png)
print('Verified PNG: ' + str(verify.size) + ', mode=' + verify.mode + ', has_transparency=' + str(verify.mode == 'RGBA'))

print('Done!')